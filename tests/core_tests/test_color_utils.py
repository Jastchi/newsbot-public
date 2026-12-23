"""Tests for palette derivation."""

import pytest

from newsbot.color_utils import contrast_ratio, derive_color_palette

DARK_SURFACE = "#141821"
NAVY = "#0a1a4a"


def test_contrast_ratio_matches_wcag_reference_values():
    assert contrast_ratio("#000000", "#ffffff") == pytest.approx(21)
    assert contrast_ratio("#777777", "#ffffff") == pytest.approx(4.48, abs=0.01)


@pytest.mark.parametrize(
    "color",
    [NAVY, "#000000", "#0000ff", "#7c2d12", "#5b6ee8", "#ffff00", "#ffffff"],
)
def test_primary_variants_are_readable(color):
    palette = derive_color_palette(color, color)
    primary = palette["hero_color_primary_on_dark"]
    assert contrast_ratio(primary, DARK_SURFACE) >= 4.5
    assert (
        contrast_ratio(palette["hero_color_primary_on_light"], "#ffffff") >= 4.5
    )


def test_navy_is_lifted_but_stays_blue_and_light_mode_is_untouched():
    palette = derive_color_palette(NAVY, NAVY)
    lifted = palette["hero_color_primary_on_dark"]

    assert contrast_ratio(NAVY, DARK_SURFACE) < 1.5
    assert int(lifted[5:7], 16) > int(lifted[1:3], 16)
    assert palette["hero_color_primary_on_light"] == NAVY


def test_readable_primary_is_not_changed_for_dark_mode():
    palette = derive_color_palette("#ffb347", "#ffb347")
    assert palette["hero_color_primary_on_dark"] == "#ffb347"
