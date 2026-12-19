"""Every docs page's footer names the Detail it describes and links to Release notes (#245).

The class: **a page reached from one place only, and that place a list nobody reads to its
end.** Release notes was the last entry of the Reference tab's list; no page linked to it, and
the docs said nowhere which Detail they described. ``scripts/docs_version_hook.py`` writes
``Detail v1.0.0 · Release notes`` into every page's footer, and the page left the tabs.

That makes the footer line the page's only way in, so these tests hold the three things it
rests on: the number is this checkout's, the link is right from a page at any depth, and the
place in the theme the line is put into still exists. The check against the real build is
``tests/test_docs_map.py::test_every_built_page_footer_names_the_version_and_links_release_notes``;
``tests/test_docs_nav.py`` holds Release notes to being the one page outside the tabs.
"""

import importlib.util
from pathlib import Path
from types import SimpleNamespace

import material
import pytest
from mkdocs.config import load_config
from mkdocs.exceptions import PluginError

import detail

REPO = Path(__file__).resolve().parents[1]
HOOK_PATH = REPO / "scripts" / "docs_version_hook.py"


def _load_hook():
    spec = importlib.util.spec_from_file_location("docs_version_hook", HOOK_PATH)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


@pytest.fixture
def hook():
    return _load_hook()


@pytest.fixture
def config(hook):
    """The real ``mkdocs.yml`` after the hook has read the version and placed Release notes."""
    config = hook.on_config(load_config(str(REPO / "mkdocs.yml")))
    files = SimpleNamespace(
        get_file_from_path=lambda path: SimpleNamespace(url="changelog.html")
    )
    hook.on_files(files, config)
    return config


def _page(hook, body: str = "x") -> str:
    return (
        f"<html><body>{body}<footer>{hook.FOOTER}Made with</div></footer></body></html>"
    )


def test_the_footer_names_this_checkouts_version(hook, config):
    out = hook.on_post_page(
        _page(hook), page=SimpleNamespace(url="index.html"), config=config
    )
    assert (
        f'{hook.FOOTER}<div class="md-copyright__highlight">Detail v{detail.__version__} · '
        '<a href="changelog.html">Release notes</a></div>Made with' in out
    )


@pytest.mark.parametrize(
    ("page_url", "href"),
    [
        ("index.html", "changelog.html"),
        ("changelog.html", "changelog.html"),
        ("user-guides/launch-and-update.html", "../changelog.html"),
        ("how-to/detect-and-track/index.html", "../../changelog.html"),
    ],
)
def test_the_link_is_relative_to_where_the_page_sits(hook, config, page_url, href):
    # The offline docs are opened over file://, where a link from the site's root goes nowhere.
    out = hook.on_post_page(
        _page(hook), page=SimpleNamespace(url=page_url), config=config
    )
    assert f'<a href="{href}">Release notes</a>' in out


def test_the_404_page_links_from_the_sites_root(hook, config):
    # GitHub Pages serves it at whatever address was missing, so a relative link would break.
    out = hook.on_post_template(_page(hook), "404.html", config=config)
    assert '<a href="/detail/changelog.html">Release notes</a>' in out
    sitemap = "<urlset></urlset>"
    assert hook.on_post_template(sitemap, "sitemap.xml", config=config) == sitemap


def test_the_line_is_added_once_and_only_in_the_footer(hook):
    page = _page(hook, body="Detail v0.0.0 · Release notes")
    out = hook.with_footer_line(page, "1.2.3", "changelog.html")
    assert out.count("Detail v1.2.3") == 1
    assert out.index("Detail v1.2.3") > out.index("<footer>")


def test_a_page_with_no_footer_fails_the_build(hook):
    # A theme that renamed the footer would drop the only link to Release notes in silence.
    with pytest.raises(PluginError, match="nowhere to go"):
        hook.with_footer_line("<html><body>x</body></html>", "1.2.3", "changelog.html")


def test_a_build_without_release_notes_fails(hook, config):
    files = SimpleNamespace(get_file_from_path=lambda path: None)
    with pytest.raises(PluginError, match="changelog.md is not in the build"):
        hook.on_files(files, config)


def test_the_installed_theme_still_has_the_footer_the_line_goes_into(hook):
    partial = (
        Path(material.__file__).parent / "templates" / "partials" / "copyright.html"
    )
    assert hook.FOOTER in partial.read_text(encoding="utf-8-sig")


def test_the_hook_is_switched_on(hook):
    hooks = load_config(str(REPO / "mkdocs.yml")).hooks
    assert "scripts/docs_version_hook.py" in hooks
