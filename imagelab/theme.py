"""
theme.py — one visual template for every chart image-lab draws.

The BCMaterials palette (official values, _assets/brand/colors.yaml) gives each
tone one job: dark blue for actions and the main series, light blue for
selection, orange only for the ROI and the point of interest, cool greys for
secondary text, borders and surfaces. Channel colours are physical, not brand:
R, G and B keep the colours of the publication's figures, and ratio channels
take a shade of their numerator channel.

Inputs:  none (constants).
Outputs: CHANNEL_COLORS for every channel, brand_chart() for Altair charts,
         mpl_style() for matplotlib figures (calibration PNGs, homogeneity
         maps, the HTML report).
"""

from __future__ import annotations

import contextlib
from pathlib import Path

import altair as alt

from .core.plotting import CHANNEL_COLORS as _CORE_CHANNEL_COLORS

BLUE, LIGHT_BLUE, ORANGE = "#0D52A0", "#009CDE", "#FABA63"
GREY_DARK, GREY_MID, GREY_LIGHT = "#747373", "#C4C4C4", "#F4F4F4"
TEXT = "#2E2E2E"
GRID = "#E6E6E6"  # between cool grey 1 and 6: visible on white, quieter than the data
FONT_BODY, FONT_HEAD = "Open Sans", "Maven Pro"

# Ratio channels the core does not draw: a darker shade of the numerator channel,
# so B/R reads as "a blue" and R/G as "a red" before the legend is read.
CHANNEL_COLORS = {
    **_CORE_CHANNEL_COLORS,
    "RdivG": "#A93226",
    "RdivB": "#78281F",
    "GdivB": "#1E8449",
    "GdivR": "#145A32",
    "BdivR": "#1B4F72",
}
# Comparison runs and other categorical series without a physical colour.
SERIES = [BLUE, LIGHT_BLUE, GREY_DARK, "#5B8BC9", "#7FCFF0", GREY_MID]

FONT_DIR = Path(__file__).resolve().parents[1] / "static" / "fonts"


def channel_color(ch: str) -> str:
    """Colour of a channel; unknown channels are dark grey."""
    return CHANNEL_COLORS.get(ch, GREY_DARK)


def brand_chart(chart: alt.TopLevelMixin) -> alt.TopLevelMixin:
    """Apply the shared axis, legend and title style to a finished Altair chart.

    Shown with st.altair_chart(theme=None), so this, not Streamlit's theme,
    decides how a chart looks in the app and in exported specs alike.
    """
    # Explicit padding: without Streamlit's theme, Vega clips the y-axis title at the edge.
    chart = chart.properties(padding={"left": 16, "top": 8, "right": 8, "bottom": 8})
    return (
        chart.configure(font=FONT_BODY, background="#FFFFFF")
        .configure_view(stroke=None)
        .configure_axis(
            domainColor=GREY_MID,
            tickColor=GREY_MID,
            gridColor=GRID,
            labelColor=GREY_DARK,
            titleColor=TEXT,
            labelFontSize=12,
            titleFontSize=13,
            titleFontWeight=600,
        )
        .configure_legend(labelColor=TEXT, titleColor=TEXT, labelFontSize=12, titleFontSize=12)
        .configure_title(font=FONT_HEAD, color=TEXT, fontSize=15)
    )


_fonts_registered = False


def _register_fonts() -> None:
    """Make the bundled Open Sans and Maven Pro known to matplotlib (once)."""
    global _fonts_registered
    if _fonts_registered:
        return
    from matplotlib import font_manager

    for ttf in sorted(FONT_DIR.glob("*.ttf")) if FONT_DIR.is_dir() else []:
        font_manager.fontManager.addfont(str(ttf))
    _fonts_registered = True


MPL_RC = {
    # DejaVu Sans is the fallback when the package is installed without static/fonts.
    # A family list, not "sans-serif": matplotlib then falls back glyph by glyph, and
    # Open Sans lacks the superscript minus of "µM⁻¹".
    "font.family": [FONT_BODY, "DejaVu Sans"],
    "text.color": TEXT,
    "axes.labelcolor": TEXT,
    "axes.edgecolor": GREY_MID,
    "axes.titlecolor": TEXT,
    "axes.grid": False,  # the core turns the grid on per axis, with its own line style
    "grid.color": GREY_MID,
    "xtick.color": GREY_DARK,
    "ytick.color": GREY_DARK,
    "xtick.labelcolor": GREY_DARK,
    "ytick.labelcolor": GREY_DARK,
    "legend.edgecolor": GREY_MID,
    "figure.facecolor": "#FFFFFF",
    "savefig.facecolor": "#FFFFFF",
}


@contextlib.contextmanager
def mpl_style():
    """Context in which matplotlib draws in the image-lab style."""
    import matplotlib.pyplot as plt

    _register_fonts()
    with plt.rc_context(MPL_RC):
        yield
