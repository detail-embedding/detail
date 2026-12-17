"""Whether a package is installed, as a freshly started interpreter would see it.

An editable install (``pip install -e ../sam3``) registers through a ``.pth`` file in
site-packages, and Python reads ``.pth`` files only at interpreter startup. So a probe run
inside the app (``find_spec`` alone, or after ``importlib.invalidate_caches()``) keeps
answering from the startup view. A backend installed while DETAIL is open reads as missing
until a restart, while every run worker, being a fresh interpreter, sees it. A regular
(non-editable) install needs none of this: the path finder notices a new directory in
site-packages by itself.

``is_importable`` is the one probe ``detail/`` uses. It re-reads the ``.pth`` files on a
miss, the way startup does, so the app and its workers agree on what is installed. A
reinstalled *compiled* package (a CPU torch swapped for a CUDA one) is beyond any re-read:
the running process keeps the extension it already loaded, and only a restart changes it.
"""

import importlib
import importlib.metadata
import importlib.util
import re
import site


def _site_dirs() -> list[str]:
    """The directories startup reads ``.pth`` files from, in startup's order."""
    dirs = list(site.getsitepackages())
    if site.ENABLE_USER_SITE:
        dirs.append(site.getusersitepackages())
    return dirs


def refresh_site_packages() -> None:
    """Re-read every site-packages ``.pth`` file, as interpreter startup does.

    Safe to repeat: ``site.addsitedir`` skips a path entry already on ``sys.path``, and the
    ``import`` lines it re-runs (setuptools' editable finders, ``_distutils_hack``) check
    before they install a hook.
    """
    importlib.invalidate_caches()
    for path in _site_dirs():
        site.addsitedir(path)


def is_importable(module: str) -> bool:
    """Whether ``module`` would import, without importing it (Tenet 13).

    Re-reads site-packages only on a miss, so a package the app already sees costs a
    single ``find_spec``.
    """
    if importlib.util.find_spec(module) is not None:
        return True
    refresh_site_packages()
    return importlib.util.find_spec(module) is not None


def torch_requirement(requires: list[str]) -> str:
    """The ``torch`` requirement that satisfies every bound in ``requires``.

    ``requires`` is a distribution's ``Requires-Dist`` list
    (``importlib.metadata.requires``). Every bound on torch counts, whichever extra
    declares it: a reinstall replaces torch for the whole environment, so a bound from an
    extra the user may not have installed is still the safe one to keep. Returns ``torch``
    when nothing bounds it.
    """
    bounds = []
    for line in requires:
        requirement = line.split(";", 1)[0].strip()
        # The bound must start with an operator, so `torchvision` is not read as `torch`.
        match = re.fullmatch(r"torch\s*\(?\s*([<>=!~][^()]*?)?\s*\)?", requirement)
        if match and match.group(1):
            bounds.append(match.group(1).replace(" ", ""))
    return "torch" + ",".join(bounds) if bounds else "torch"


def declared_torch_requirement() -> str:
    """The ``torch`` requirement this install of detail declares (``torch_requirement``)."""
    try:
        requires = importlib.metadata.requires("detail") or []
    except importlib.metadata.PackageNotFoundError:
        requires = []
    return torch_requirement(requires)


def torch_reinstall_command(source: str) -> str:
    """The ``uv pip`` command that reinstalls torch and torchvision from ``source``.

    ``source`` picks the build (``--index-url .../cu132`` or ``--torch-backend=auto``).
    torch carries detail's declared bounds, quoted so no shell reads ``<`` as a redirect.
    Named bare, torch resolves the newest release on the index, which can be one a
    backend cannot import: torch 2.16 and SAM 3 (#211).
    """
    requirement = declared_torch_requirement()
    torch = f'"{requirement}"' if requirement != "torch" else requirement
    return (
        "uv pip install --reinstall-package torch --reinstall-package torchvision "
        f"{torch} torchvision {source}"
    )
