"""A model or trainer is reached through its registry, never by naming its class.

**The class.** A call that builds a model by naming its class (``TrainedYOLO(...)``,
``DINOv3ViT(...)``) instead of looking it up in the registry its module filled
(``TRAINED_LOADERS``, ``EMBEDDING_MODELS``, ...). A replacement registered under the same id
reaches every other call and never that one. The stored samples build (``DESIGN_PLAN.md``
§28) registers deterministic stand-ins for every model this way, and two calls bypassed
them: the training preview drew with the real ``TrainedYOLO`` bound when
``pipeline/training.py`` was imported, failed on the stand-in's weights inside its
best-effort handler, and every model of a sample set recorded ``preview: null`` with no
``preview.png`` where a real run writes both; and ``subject_frames`` asked the real
``DINOv3ViT`` whether it was installed, so a varied example-frame draw would fall back to
shape features where a real build uses DINOv3's.

**How it hid.** Nothing failed. The preview is cosmetic, so its handler swallows any error,
and the build's coverage check finds a file no probe claims but cannot see a file that was
never written. The preview also named one loader for every trainer, where detection
resolves a trained model through its family's ``TRAINED_LOADERS`` entry.

**The rule.** Outside the module that defines it, no code in ``detail/`` imports a class
registered in a model registry, ``TRAINED_LOADERS`` or ``TRAINERS``: it is looked up in
the registry. The keypoint student has no registry (the resolver builds it from a model
record), so the stand-ins replace it on its module, and it is imported only inside the
function that uses it, where the import reads the module at call time. ``ALLOWED`` lists
the exceptions, each with its reason; an entry that no longer matches an import fails.

Swept (every import of a model or trainer class in ``detail/``): fixed,
``pipeline/training.py`` (the preview, now ``TRAINED_LOADERS[trainer.model_family]``) and
``pipeline/subject_frames.py`` (both calls, now ``EMBEDDING_MODELS``); already by
function-level import, ``api/models.py``, ``models/imported.py`` and ``models/resolve.py``
(the student); deliberately not, ``DINOv3Match.backbone_class`` and
``DINOv3ConvHead.backbone_class`` (in ``ALLOWED``).
"""

from __future__ import annotations

import ast
from pathlib import Path

import pytest

from detail.api._runner_modules import _BASE_RUNNERS
from detail.core import registries
from detail.executor.runners import import_runner_modules

REPO = Path(__file__).resolve().parents[2]
PACKAGE = REPO / "detail"

#: Model classes with no registry, imported only inside a function, as ``(module, name)``.
UNREGISTERED_MODELS: dict[tuple[str, str], str] = {
    ("detail.models.yolo_pose", "TrainedYoloPose"): (
        "the keypoint student: the resolver builds it from a model record"
    ),
}

#: ``(file, class)`` pairs allowed to import a registered class, and why.
ALLOWED: dict[tuple[str, str], str] = {
    ("detail/models/keypoint_heads/dinov3_conv_head.py", "DINOv3ViT"): (
        "as dinov3_match: the backbone it reads patch features from, declared by class"
    ),
    ("detail/models/patch_match/dinov3_match.py", "DINOv3ViT"): (
        "the matcher's own backbone declaration (backbone_class), which a "
        "replacement matcher overrides"
    ),
}


def _registered_classes() -> set[tuple[str, str]]:
    """Every Detail class in a model registry, ``TRAINED_LOADERS`` or ``TRAINERS``."""
    import_runner_modules(_BASE_RUNNERS)
    registries_to_read = [registry for _, registry in registries.MODEL_REGISTRIES]
    registries_to_read += [registries.TRAINED_LOADERS, registries.TRAINERS]
    return {
        (cls.__module__, cls.__name__)
        for registry in registries_to_read
        for cls in registry.values()
        if cls.__module__.startswith("detail.")
    }


def _class_imports(source: str) -> list[tuple[int, str, str, bool]]:
    """``(line, module, name, at top level)`` for every ``from <module> import <name>``."""
    found = []

    def visit(node: ast.AST, top: bool) -> None:
        for child in ast.iter_child_nodes(node):
            if isinstance(child, ast.ImportFrom) and child.module:
                for alias in child.names:
                    found.append((child.lineno, child.module, alias.name, top))
            inside = isinstance(
                child, (ast.FunctionDef, ast.AsyncFunctionDef, ast.Lambda)
            )
            visit(child, top and not inside)

    visit(ast.parse(source), True)
    return found


def _violations(
    source: str, relative: str, registered: set[tuple[str, str]]
) -> list[str]:
    out = []
    for line, from_module, name, top in _class_imports(source):
        where = f"{relative}:{line}: imports {name}"
        if (from_module, name) in registered and (relative, name) not in ALLOWED:
            out.append(f"{where}; look it up in its registry")
        if (from_module, name) in UNREGISTERED_MODELS and top:
            out.append(f"{where} at the top level; import it inside the function")
    return out


def _package_files() -> list[Path]:
    return sorted(p for p in PACKAGE.rglob("*.py") if "__pycache__" not in p.parts)


def test_no_code_names_a_model_or_trainer_class():
    registered = _registered_classes()
    found = []
    for path in _package_files():
        relative = path.relative_to(REPO).as_posix()
        source = path.read_text(encoding="utf-8-sig")
        found += _violations(source, relative, registered)
    assert found == []


def test_every_allowed_import_still_happens():
    registered = _registered_classes()
    for (relative, name), reason in ALLOWED.items():
        source = (REPO / relative).read_text(encoding="utf-8-sig")
        imported = {n for _, m, n, _ in _class_imports(source) if (m, n) in registered}
        assert name in imported, f"{relative} no longer imports {name}: {reason}"


def test_every_unregistered_model_is_still_a_class_of_its_module():
    import importlib

    for module, name in UNREGISTERED_MODELS:
        assert isinstance(getattr(importlib.import_module(module), name), type)


@pytest.mark.parametrize(
    ("source", "expected"),
    [
        (
            "from detail.models.trained_yolo import TrainedYOLO\n",
            "detail/pipeline/x.py:1: imports TrainedYOLO; look it up in its registry",
        ),
        (
            "def f():\n    from detail.models.dinov3 import DINOv3ViT\n",
            "detail/pipeline/x.py:2: imports DINOv3ViT; look it up in its registry",
        ),
        (
            "from detail.models.yolo_pose import TrainedYoloPose\n",
            "detail/pipeline/x.py:1: imports TrainedYoloPose at the top level; "
            "import it inside the function",
        ),
    ],
)
def test_the_scan_catches_a_named_model_class(source, expected):
    registered = _registered_classes()
    assert _violations(source, "detail/pipeline/x.py", registered) == [expected]


def test_the_scan_passes_a_registry_lookup_and_a_function_level_student():
    source = (
        "from detail.core.registries import TRAINED_LOADERS\n"
        "def f():\n"
        "    from detail.models.yolo_pose import TrainedYoloPose\n"
        "    return TRAINED_LOADERS['yolo'], TrainedYoloPose\n"
    )
    assert _violations(source, "detail/pipeline/x.py", _registered_classes()) == []
