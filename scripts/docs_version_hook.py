"""mkdocs hook — every page's footer names the Detail it describes and links to Release notes.

The docs said nowhere which Detail they were written for, and Release notes had one way in: the
last entry of the Reference tab's list (#245). The footer of every page now reads
``Detail v1.0.0 · Release notes``.

The number is read from ``pyproject.toml`` beside ``mkdocs.yml``, not from an imported
``detail``: ``mkdocs`` is a console script, so in a worktree ``import detail`` finds the main
checkout and would print that checkout's number. ``tests/test_release_notes.py`` holds the file
to ``detail.__version__``. The same ``mkdocs.yml`` builds the docs the app opens
(``detail/docs_access.py``), so there the footer names the copy the user is running.

Release notes is in no tab: this footer line is its way in, from every page, so
``mkdocs.yml`` lists it under ``not_in_nav``. ``tests/test_docs_nav.py`` allows a page there
only if this hook links it.

The header's version is not written here. The theme shows the newest GitHub Release beside the
repository link by itself, fetched in the reader's browser, so it is absent offline and names
the newest release, not this build.

Guard: ``tests/test_docs_version.py``.
"""

import tomllib
from pathlib import Path
from urllib.parse import urlsplit

from mkdocs.exceptions import PluginError
from mkdocs.utils import get_relative_url

#: The page the footer links to, docs-relative. The one page ``not_in_nav`` may name.
RELEASE_NOTES = "changelog.md"
#: Where the theme's footer starts (Material's ``partials/copyright.html``).
FOOTER = '<div class="md-copyright">'
LINE = (
    '<div class="md-copyright__highlight">'
    'Detail v{version} · <a href="{href}">Release notes</a>'
    "</div>"
)

_VERSION_KEY = "detail_version"
_NOTES_URL_KEY = "release_notes_url"


def detail_version(config) -> str:
    """The version in the ``pyproject.toml`` beside this build's ``mkdocs.yml``."""
    with (Path(config.config_file_path).parent / "pyproject.toml").open("rb") as file:
        return tomllib.load(file)["project"]["version"]


def with_footer_line(output: str, version: str, href: str) -> str:
    """``output`` with the version line first in the theme's footer.

    Raises:
        PluginError: the page has no footer to put it in. A theme that renamed the footer
            would otherwise drop the line, and with it the only link to Release notes.
    """
    if FOOTER not in output:
        raise PluginError(
            f"scripts/docs_version_hook.py: no {FOOTER!r} in the rendered page, so the "
            "version line and the link to Release notes have nowhere to go. The theme's "
            "footer has changed: update FOOTER."
        )
    return output.replace(FOOTER, FOOTER + LINE.format(version=version, href=href), 1)


def on_config(config, **_kwargs):
    """Read the version once per build."""
    config.extra[_VERSION_KEY] = detail_version(config)
    return config


def on_files(files, config, **_kwargs):
    """Find where the build puts Release notes, so each page can link to it relatively."""
    notes = files.get_file_from_path(RELEASE_NOTES)
    if notes is None:
        raise PluginError(
            f"scripts/docs_version_hook.py: docs/{RELEASE_NOTES} is not in the build, and "
            "every page's footer links to it."
        )
    config.extra[_NOTES_URL_KEY] = notes.url
    return files


def on_post_page(output: str, page, config, **_kwargs) -> str:
    """Add the line to a page, linking from where that page sits."""
    href = get_relative_url(config.extra[_NOTES_URL_KEY], page.url)
    return with_footer_line(output, config.extra[_VERSION_KEY], href)


def on_post_template(output_content: str, template_name: str, config, **_kwargs) -> str:
    """Add the line to the 404 page, which is served at whatever address was missing, so its
    link starts from the site's root. Every other static template (``sitemap.xml``) has no
    footer and is left alone."""
    if template_name != "404.html":
        return output_content
    root = urlsplit(config.site_url or "/").path
    href = root.rstrip("/") + "/" + config.extra[_NOTES_URL_KEY]
    return with_footer_line(output_content, config.extra[_VERSION_KEY], href)
