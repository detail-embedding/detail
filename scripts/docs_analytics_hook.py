"""mkdocs hook — GoatCounter page counts only on the published site.

GoatCounter sets no cookies, so the site needs no consent banner. ``mkdocs.yml`` names the counter
(``extra.goatcounter``) and the footer note that tells a visitor about it (``copyright``); this
hook adds GoatCounter's script to each page.

Only the GitHub Pages build should carry either. The same ``mkdocs.yml`` builds the docs the app
opens on the user's machine (``detail/docs_access.py``, the Docs page and ``detail docs``);
counting there would report a user's help reading from inside the app. ``mkdocs serve`` and a
fork's build would count as visits to the published site.

So counting is opt-in: ``.github/workflows/docs.yml`` sets ``DETAIL_DOCS_ANALYTICS=true`` on its
build, and every other build drops the config. The offline build drops it even when the variable
leaks in from the user's shell. Guard: ``tests/test_docs_analytics.py``.
"""

import os

ANALYTICS_ENV = "DETAIL_DOCS_ANALYTICS"
OFFLINE_ENV = "DETAIL_DOCS_OFFLINE"
SCRIPT = (
    '<script data-goatcounter="{url}" async src="https://gc.zgo.at/count.js"></script>'
)


def analytics_enabled() -> bool:
    """True only for the published site's build."""
    return (
        os.environ.get(ANALYTICS_ENV) == "true"
        and os.environ.get(OFFLINE_ENV) != "true"
    )


def on_config(config, **_kwargs):
    """Drop the counter and its footer note unless publishing."""
    if analytics_enabled():
        return config
    config.extra.pop("goatcounter", None)
    config.copyright = None
    return config


def _with_counter(output: str, config) -> str:
    """Add GoatCounter's script to the page head when the counter survived ``on_config``."""
    url = config.extra.get("goatcounter") if config is not None else None
    if not url:
        return output
    return output.replace("</head>", SCRIPT.format(url=url) + "\n</head>", 1)


def on_post_page(output: str, config=None, **_kwargs) -> str:
    """Count every docs page."""
    return _with_counter(output, config)


def on_post_template(output_content: str, template_name: str, config=None) -> str:
    """Count the 404 page too: GitHub Pages serves it at the missing URL, so GoatCounter records
    the broken link a visitor followed. ``on_post_page`` never sees it — mkdocs renders it as a
    static template. Every other static template (``sitemap.xml``) is left alone."""
    if template_name != "404.html":
        return output_content
    return _with_counter(output_content, config)
