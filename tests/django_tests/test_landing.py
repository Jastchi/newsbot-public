"""Tests for the public landing page's fonts and dark-mode palette."""

import random
import re

import pytest
from django.contrib.staticfiles import finders
from django.urls import reverse

from newsbot.color_utils import contrast_ratio, derive_color_palette

NAVY = {"p": "#0a1a4a", "s": "#101c3c", "m": "#0c1840"}
PAGE_URL = "http://landing.test/"


@pytest.fixture
def landing_html(client, db, monkeypatch):
    """Landing page rendered with a dark navy palette."""
    monkeypatch.setattr(
        "web.newsserver.views.published_palettes", lambda: [NAVY]
    )
    response = client.get(reverse("newsserver:landing"))
    assert response.status_code == 200
    return response.content.decode()


@pytest.fixture
def open_landing(landing_html, chromium):
    """Return a function that opens the page in a given colour scheme."""

    def _open(scheme, stored_theme=None):
        page = chromium.new_context(color_scheme=scheme).new_page()
        page.route(
            "**/*",
            lambda route: route.fulfill(
                body=landing_html if route.request.url == PAGE_URL else "",
                content_type="text/html",
            ),
        )
        if stored_theme:
            page.add_init_script(
                f"localStorage.setItem('newsbot-theme', '{stored_theme}')"
            )
        page.goto(PAGE_URL)
        page.add_style_tag(content="* { transition: none !important; }")
        return page

    return _open


def _hex(css_color):
    channels = re.findall(r"\d+", css_color)[:3]
    return "#" + "".join(f"{int(c):02x}" for c in channels)


def _style(locator, prop):
    return _hex(locator.evaluate(f"el => getComputedStyle(el).{prop}"))


def test_fonts_are_self_hosted_and_ship_their_licence(landing_html):
    fonts = re.findall(r"newsserver/fonts/([\w-]+)\.woff2", landing_html)
    assert sorted(fonts) == ["archivo", "libre-franklin"]
    assert "fonts.googleapis.com" not in landing_html
    assert "fonts.gstatic.com" not in landing_html

    for font in fonts:
        assert finders.find(f"newsserver/fonts/{font}.woff2")
        licence = finders.find(f"newsserver/fonts/{font}-OFL.txt")
        assert licence, f"no licence shipped for {font}"
        with open(licence) as f:
            text = f.read()
        assert text.startswith("Copyright")
        assert "SIL OPEN FONT LICENSE Version 1.1" in text


@pytest.mark.parametrize(
    ("scheme", "stored_theme"),
    [("dark", None), ("light", "dark"), ("dark", "dark")],
)
def test_navy_accent_is_readable_in_dark_mode(
    open_landing, scheme, stored_theme
):
    page = open_landing(scheme, stored_theme)
    surface = _style(page.get_by_role("contentinfo"), "backgroundColor")
    assert surface == "#141821"

    for text in (
        page.get_by_role("navigation").get_by_text("B", exact=True),
        page.get_by_role("link", name="github.com/Jastchi/newsbot-public"),
        page.get_by_text("Top story · 4 sources"),
    ):
        assert contrast_ratio(_style(text, "color"), surface) >= 4.5


@pytest.mark.parametrize("scheme", ["light", "dark"])
@pytest.mark.parametrize("primary", [NAVY["p"], "#ffd700"])
def test_accent_word_and_buttons_are_readable(open_landing, scheme, primary):
    page = open_landing(scheme)
    page.evaluate("p => applyPalette({p: p, s: p, m: p})", primary)

    paper = _style(page.locator("body"), "backgroundColor")
    accent = page.get_by_role("heading", level=1).get_by_text("stories.")
    assert contrast_ratio(_style(accent, "color"), paper) >= 4.5
    for name in ("Sign in to the app", "Sign in →"):
        button = page.get_by_role("link", name=name)
        background = _style(button, "backgroundColor")
        assert contrast_ratio(_style(button, "color"), background) >= 4.5
        assert contrast_ratio(background, paper) >= 4.5


@pytest.mark.parametrize(
    ("scheme", "stored_theme"), [("light", None), ("dark", "light")]
)
def test_light_mode_keeps_a_readable_sampled_colour(
    open_landing, scheme, stored_theme
):
    page = open_landing(scheme, stored_theme)
    accent = page.get_by_role("navigation").get_by_text("B", exact=True)
    assert _style(accent, "color") == NAVY["p"]


def test_js_palette_port_matches_python(open_landing):
    rng = random.Random(0)
    colors = ["#000000", "#ffffff", "#808080", NAVY["p"], NAVY["s"]]
    colors += [f"#{rng.randrange(0x1000000):06x}" for _ in range(19995)]

    results = open_landing("light").evaluate(
        "colors => colors.map(c => derivePalette(c, c))", colors
    )

    for color, js in zip(colors, results, strict=True):
        py = derive_color_palette(color, color)
        assert js["pLight"] == py["hero_color_primary_on_light"], color
        assert js["pDark"] == py["hero_color_primary_on_dark"], color
