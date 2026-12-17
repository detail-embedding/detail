"""What the docs say runs on a Mac matches what the models declare.

`README.md`, `docs/getting-started.md` (What runs on a Mac) and `docs/user-guides/index.md`
tell a user that a Mac with Apple silicon runs every model except SAM 3. The fact is owned by
each model class's `supported_backends`: a model runs on a Mac when it lists `mps`. The
user-guides index once said a Mac could run none of the models, while the README said the
opposite; a test on a real Mac showed DINOv3 and YOLO running on MPS and only SAM 3 refusing.

The class: prose repeating a fact the model registry owns. When a model that cannot run on
`mps` is added, or SAM 3 gains an `mps` path, this test fails, and the three pages above are the
ones to change with it.
"""

from pathlib import Path

from detail.api.models import all_models
from detail.core.registries import TRAINED_LOADERS
from detail.core.registries import TRAINERS

_REPO_ROOT = Path(__file__).resolve().parents[2]
_MAC_PAGES = (
    _REPO_ROOT / "README.md",
    _REPO_ROOT / "docs" / "getting-started.md",
    _REPO_ROOT / "docs" / "user-guides" / "index.md",
)
# What the pages above name as the one thing a Mac cannot run.
_DOCUMENTED_NOT_ON_A_MAC = {"sam3"}


def _not_on_apple_silicon(classes: dict[str, type]) -> set[str]:
    """The ids whose class does not list the Apple-silicon backend."""
    return {
        model_id
        for model_id, cls in classes.items()
        if "mps" not in getattr(cls, "supported_backends", [])
    }


def _everything_a_user_runs() -> dict[str, type]:
    classes = {model_id: cls for model_id, (_role, cls) in all_models().items()}
    classes.update({f"trained:{k}": v for k, v in TRAINED_LOADERS.items()})
    classes.update({f"trainer:{k}": v for k, v in TRAINERS.items()})
    return classes


def test_only_the_documented_models_cannot_run_on_a_mac():
    classes = _everything_a_user_runs()
    assert "sam3" in classes and any(k.startswith("trainer:") for k in classes)
    assert _not_on_apple_silicon(classes) == _DOCUMENTED_NOT_ON_A_MAC


def test_the_check_would_catch_a_new_cuda_only_model():
    class CudaOnly:
        supported_backends = ["cuda"]

    class Anywhere:
        supported_backends = ["cuda", "mps", "cpu"]

    assert _not_on_apple_silicon({"a": CudaOnly, "b": Anywhere}) == {"a"}


def test_each_mac_page_names_apple_silicon_and_sam3():
    for page in _MAC_PAGES:
        text = page.read_text(encoding="utf-8-sig").casefold()
        assert "apple silicon" in text, page.name
        assert "sam 3" in text, page.name
        assert "any mac" not in text, page.name
