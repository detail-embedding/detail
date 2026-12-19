"""GoatCounter counts page views on the published docs site and nowhere else.

The class: ``mkdocs.yml`` builds the published site, the offline docs the app opens, and every
``mkdocs serve``, so a counter configured there reaches all three unless something removes it.
In the app that would report a user's help reading from inside the app.
``scripts/docs_analytics_hook.py`` drops the counter and its footer note unless the build opts
in; these tests run that hook on the real ``mkdocs.yml`` and a page, and check the real
offline-build environment.
"""

import importlib.util
from pathlib import Path

import pytest
from mkdocs.config import load_config

from detail import docs_access

REPO = Path(__file__).resolve().parents[1]
HOOK_PATH = REPO / "scripts" / "docs_analytics_hook.py"
COUNTER_URL = "https://detail.goatcounter.com/count"
PAGE = "<html><head><title>x</title></head><body>x</body></html>"


def _load_hook():
    spec = importlib.util.spec_from_file_location("docs_analytics_hook", HOOK_PATH)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


@pytest.fixture
def hook():
    return _load_hook()


def _built_page(monkeypatch, **env: str) -> tuple[object, str]:
    """The real ``mkdocs.yml`` after the hook, and a page rendered with it."""
    for name in ("DETAIL_DOCS_ANALYTICS", "DETAIL_DOCS_OFFLINE"):
        monkeypatch.delenv(name, raising=False)
    for name, value in env.items():
        monkeypatch.setenv(name, value)
    hook = _load_hook()
    config = hook.on_config(load_config(str(REPO / "mkdocs.yml")))
    return config, hook.on_post_page(PAGE, config=config)


def test_published_build_counts_without_a_footer_note(monkeypatch):
    config, page = _built_page(monkeypatch, DETAIL_DOCS_ANALYTICS="true")
    assert f'data-goatcounter="{COUNTER_URL}"' in page
    assert page.index("gc.zgo.at/count.js") < page.index("</head>")
    assert config.copyright is None
    assert "consent" not in config.extra


def test_default_build_does_not_count(monkeypatch):
    config, page = _built_page(monkeypatch)
    assert page == PAGE
    assert "goatcounter" not in config.extra
    assert config.copyright is None


def test_offline_build_does_not_count_even_when_opted_in(monkeypatch):
    config, page = _built_page(
        monkeypatch, DETAIL_DOCS_ANALYTICS="true", DETAIL_DOCS_OFFLINE="true"
    )
    assert page == PAGE
    assert "goatcounter" not in config.extra
    assert config.copyright is None


def test_published_404_page_counts_and_sitemap_does_not(monkeypatch):
    """GitHub Pages serves 404.html at the missing URL, so its count names the broken link."""
    monkeypatch.setenv("DETAIL_DOCS_ANALYTICS", "true")
    monkeypatch.delenv("DETAIL_DOCS_OFFLINE", raising=False)
    hook = _load_hook()
    config = hook.on_config(load_config(str(REPO / "mkdocs.yml")))
    not_found = hook.on_post_template(PAGE, template_name="404.html", config=config)
    assert f'data-goatcounter="{COUNTER_URL}"' in not_found
    # Only the template's name keeps the script out — the page has a head it could go in.
    assert (
        hook.on_post_template(PAGE, template_name="sitemap.xml", config=config) == PAGE
    )


def test_default_404_page_does_not_count(monkeypatch):
    for name in ("DETAIL_DOCS_ANALYTICS", "DETAIL_DOCS_OFFLINE"):
        monkeypatch.delenv(name, raising=False)
    hook = _load_hook()
    config = hook.on_config(load_config(str(REPO / "mkdocs.yml")))
    assert hook.on_post_template(PAGE, template_name="404.html", config=config) == PAGE


def test_hook_is_registered_in_mkdocs_yml():
    text = (REPO / "mkdocs.yml").read_text(encoding="utf-8-sig")
    assert "scripts/docs_analytics_hook.py" in text


def test_app_build_sets_the_offline_variable(hook):
    """The app's build is the one the hook must recognise as offline."""
    source = Path(docs_access.__file__).read_text(encoding="utf-8-sig")
    assert f'{hook.OFFLINE_ENV}="true"' in source


def test_only_the_docs_workflow_opts_in(hook):
    workflows = REPO / ".github" / "workflows"
    opted_in = [
        p.name
        for p in sorted(workflows.glob("*.yml"))
        if hook.ANALYTICS_ENV in p.read_text(encoding="utf-8-sig")
    ]
    assert opted_in == ["docs.yml"]
