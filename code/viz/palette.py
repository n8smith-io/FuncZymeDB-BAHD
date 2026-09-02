#!/usr/bin/env python3
"""
palette.py

The single definition of figure colour for the whole project.

Every manuscript figure draws from **plasma**. That is a decision about the
palette, not about the colormap argument of one plotting call: plasma is
perceptually uniform and monotone in lightness, so a sequential fill can be read
as a magnitude by eye, it survives greyscale printing, and it stays separable
under the common colour-vision deficiencies. Mixing in a second ramp for one
panel would break all three properties for that panel only, which is worse than
using a ramp nobody likes everywhere.

Two jobs, two rules:

- **Magnitude** -- fill on a continuous plasma ramp (:func:`plasma_cmap`,
  :func:`sequential_norm`). Zero is *not* the bottom of the ramp; it gets
  :data:`ZERO_COLOR`, because "none measured" is a different statement from
  "the smallest measured value".
- **Identity** -- a fixed number of discrete steps sampled from the same ramp
  (:func:`plasma_colors`, :func:`plasma_middle_colors`), assigned in a fixed
  order and never cycled. Categories with no ordering that also have no data get
  :data:`NEUTRAL_GREY`; an explicit "Unclassified" bucket gets
  :data:`UNCLASSIFIED_GREY`. Both greys are off-ramp on purpose, so a grey cell
  can never be misread as a low value.

**Four identity steps is the measured ceiling, not a style preference.** Plasma
is a lightness sweep, so adjacent samples differ mostly in lightness and the
CVD margin collapses as steps are added. Sampled evenly with the endpoints
dropped, worst-pair separation (OKLab delta-E x100, all pairs, white surface)
runs:

===== ============== =============== ==================
steps worst protan   worst normal    verdict
===== ============== =============== ==================
3     16.8           22.1            pass
4      8.4           17.0            pass, at the floor
5      4.4           14.2            **fail both**
===== ============== =============== ==================

So three is comfortable, four is the limit and needs a second cue, and five is
not a palette -- fold the tail into "Other", facet, or use the curated
assignment in ``data/viz/color_choices.json`` (:func:`pathway_colors`,
:func:`superclass_colors`), which was searched for pairwise delta-E separation
instead of sampled off a ramp.

One caveat applies at every step count: the light end of plasma sits below 3:1
against white, so a mark filled from the top of the ramp must carry a visible
label or a border. It cannot be identified by its fill alone.

Regenerate the reference swatch sheets:

    python code/viz/palette.py --outdir results/figures/shared/palette

Ported from the pre-restructure ``color/`` directory (``plasma_palette.py`` and
``color_palette.py``), which lived outside the code tree and wrote to a
hard-coded absolute path.
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Dict, Iterable, List, Optional, Sequence, Tuple

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from matplotlib.colors import Colormap, Normalize

REPO_ROOT = Path(__file__).resolve().parents[2]
COLOR_CHOICES = REPO_ROOT / "data" / "viz" / "color_choices.json"

#: The one ramp. Anything sequential in a manuscript figure uses this name.
RAMP = "plasma"

#: Off-ramp neutrals. Never produced by sampling plasma, so they cannot be
#: mistaken for a value: grey means "no measurement", not "a small one".
NEUTRAL_GREY = "#BDBDBD"
UNCLASSIFIED_GREY = "#636363"
ZERO_COLOR = "#EDEDED"

#: Ink. Text and rules never wear a series colour -- a coloured mark next to a
#: label carries the identity, and the label itself stays readable in print.
INK = "#1A1A1A"
MUTED_INK = "#4D4D4D"
FAINT_INK = "#8C8C8C"
RULE = "#D9D9D9"

#: Shared type stack, so panels composed side by side in Illustrator match.
FONT_FAMILY = ["Arial", "Helvetica", "DejaVu Sans"]

#: Print settings, per code/conventions.md: every figure ships an *editable*
#: SVG. Matplotlib's default converts text to outlines, which is vector but not
#: text -- a label cannot be retyped, restyled or searched, and a figure being
#: assembled into a multi-panel layout is exactly where that bites. `none`
#: emits real <text> elements resolved against the viewer's fonts; 42 is
#: TrueType, so PDF text stays selectable too.
PRINT_RCPARAMS = {
    "svg.fonttype": "none",
    "pdf.fonttype": 42,
    "ps.fonttype": 42,
}


def apply_print_rcparams() -> None:
    """Opt the process into the project's print settings.

    Called on import: importing this module *is* the declaration that a script
    draws project figures, and several existing scripts already set the same
    three values privately.
    """
    plt.rcParams.update(PRINT_RCPARAMS)


apply_print_rcparams()


def plasma_cmap() -> Colormap:
    """The project colormap, for continuous fills and colorbars."""
    return plt.colormaps[RAMP]


def rgba_to_hex(rgba: Sequence[float]) -> str:
    return "#{:02X}{:02X}{:02X}".format(
        int(round(rgba[0] * 255)), int(round(rgba[1] * 255)), int(round(rgba[2] * 255))
    )


def plasma_colors(n: int, *, lo: float = 0.0, hi: float = 1.0) -> List[str]:
    """``n`` hex steps sampled evenly from plasma between ``lo`` and ``hi``.

    The default span includes both endpoints -- near-black at 0.0 and near-yellow
    at 1.0 -- which is right for a ramp legend and wrong for categories, where
    the dark end reads as "axis" and the light end vanishes on white. Use
    :func:`plasma_middle_colors` for identity.
    """
    if n < 1:
        raise ValueError(f"n must be >= 1, got {n}.")
    cmap = plasma_cmap()
    positions = np.linspace(lo, hi, n) if n > 1 else np.array([(lo + hi) / 2])
    return [rgba_to_hex(cmap(float(p))) for p in positions]


#: Identity steps beyond this are not separable off this ramp; see the module
#: docstring for the measured delta-E table.
MAX_IDENTITY_STEPS = 4


def plasma_middle_colors(n: int = 4, *, allow_unsafe: bool = False) -> List[str]:
    """``n`` identity steps with the ramp endpoints dropped.

    Reproduces the mapping already used by ``code/ml/aggregate_summary.py`` and
    ``code/viz/plot_unchar_feature_timing_scatter.py`` at the default ``n=4``:
    six samples across the full ramp, endpoints discarded. Those two modules
    each carry a private copy of this function and should call here instead.

    Raises above :data:`MAX_IDENTITY_STEPS` rather than returning colours that
    two readers in a hundred cannot tell apart. ``allow_unsafe=True`` is for
    reference sheets that exist to *show* the degradation.
    """
    if n < 1:
        raise ValueError(f"n must be >= 1, got {n}.")
    if n > MAX_IDENTITY_STEPS and not allow_unsafe:
        raise ValueError(
            f"{n} identity steps off plasma is not separable: at 5 steps the worst "
            "adjacent pair is delta-E 4.4 under protanopia and 14.2 under normal "
            f"vision, against floors of 8 and 15. Use at most {MAX_IDENTITY_STEPS} "
            "and fold the rest into 'Other', facet the chart, or take curated "
            "colours from data/viz/color_choices.json. Pass allow_unsafe=True only "
            "to demonstrate the problem."
        )
    return plasma_colors(n + 2)[1:-1]


def plasma_plus_grey(n: int) -> List[str]:
    """``n`` plasma steps followed by the neutral grey.

    The layout of the pre-restructure ``plasma_{5,6,7}color_plusgrey`` sheets:
    the categories that carry data, then one slot for the ones that do not.
    """
    return plasma_colors(n) + [NEUTRAL_GREY]


def sequential_norm(
    values: Iterable[float], *, vmin: Optional[float] = None, vmax: Optional[float] = None
) -> Normalize:
    """Linear normalisation anchored at zero unless ``vmin`` says otherwise.

    Anchoring at zero keeps fills comparable between panels of one figure and
    between figures: a cell of a given brightness means the same count wherever
    it appears. A ramp rescaled to each panel's own minimum does not.
    """
    finite = [float(v) for v in values if v is not None and np.isfinite(v)]
    if not finite:
        return Normalize(vmin=0.0, vmax=1.0)
    low = 0.0 if vmin is None else float(vmin)
    high = max(finite) if vmax is None else float(vmax)
    if high <= low:
        high = low + 1.0
    return Normalize(vmin=low, vmax=high)


def sequential_fill(
    value: float,
    norm: Normalize,
    *,
    zero_color: str = ZERO_COLOR,
) -> str:
    """Fill for one magnitude, with zero held off the ramp."""
    if value is None or not np.isfinite(value) or value <= 0:
        return zero_color
    return rgba_to_hex(plasma_cmap()(norm(float(value))))


def readable_ink(hex_color: str) -> str:
    """Ink that stays legible on ``hex_color``.

    Plasma sweeps from near-black to near-yellow, so a label placed inside a
    filled mark needs to flip. Relative luminance per WCAG, threshold at the
    point where the two inks have equal contrast against the fill.
    """
    rgb = matplotlib.colors.to_rgb(hex_color)
    channels = [c / 12.92 if c <= 0.04045 else ((c + 0.055) / 1.055) ** 2.4 for c in rgb]
    luminance = 0.2126 * channels[0] + 0.7152 * channels[1] + 0.0722 * channels[2]
    return INK if luminance > 0.45 else "#FFFFFF"


# -- curated category colours --------------------------------------------


def load_color_choices(path: Path | str = COLOR_CHOICES) -> Dict[str, Dict[str, Dict[str, str]]]:
    """Read the curated pathway/superclass assignment.

    This file is a tracked input, not a build product: it records manual hue
    anchors (terpenoids yellow, alkaloids magenta, flavonoids red, phenyl* green,
    fatty* blue) and the accepted output of a delta-E separation search over
    them. Re-running ``color_palette.py --optimize-colors`` explores the same
    space but does not reproduce the same assignment.
    """
    path = Path(path)
    if not path.exists():
        raise FileNotFoundError(
            f"{path} is missing. It is tracked in git; restore it rather than "
            "regenerating, or figures will silently recolour their categories."
        )
    with open(path, "r", encoding="utf-8") as handle:
        return json.load(handle)


def _hex_map(section: Dict[str, Dict[str, str]]) -> Dict[str, str]:
    return {label: entry["hex"] for label, entry in section.items()}


def pathway_colors(path: Path | str = COLOR_CHOICES) -> Dict[str, str]:
    """NPClassifier pathway -> hex."""
    return _hex_map(load_color_choices(path)["pathways"])


def superclass_colors(path: Path | str = COLOR_CHOICES) -> Dict[str, str]:
    """NPClassifier superclass -> hex."""
    return _hex_map(load_color_choices(path)["superclasses"])


# -- reference sheets ----------------------------------------------------


def _swatch_sheet(n_colors: int, title: str) -> Tuple[plt.Figure, List[str]]:
    hexes = plasma_plus_grey(n_colors)
    gradient = np.vstack([np.linspace(0, 1, 500)] * 2)

    fig, ax = plt.subplots(figsize=(10, 4))
    ax.imshow(gradient, aspect="auto", cmap=plasma_cmap())
    ax.set_axis_off()
    ax.text(
        0.5,
        -0.12,
        title,
        ha="center",
        va="center",
        fontsize=13,
        color=INK,
        family=FONT_FAMILY,
        transform=ax.transAxes,
    )

    width = 1 / len(hexes)
    for i, color in enumerate(hexes):
        ax.add_patch(
            plt.Rectangle(
                (i * width, -0.32),
                width,
                0.12,
                color=color,
                transform=ax.transAxes,
                clip_on=False,
            )
        )
        ax.text(
            (i + 0.5) * width,
            -0.39,
            color,
            ha="center",
            va="center",
            fontsize=9,
            color=MUTED_INK,
            family=FONT_FAMILY,
            transform=ax.transAxes,
        )
    return fig, hexes


def write_reference_sheets(outdir: Path | str) -> Dict[str, List[str]]:
    """Regenerate the plasma swatch sheets as SVG plus a PDF print copy."""
    outdir = Path(outdir)
    outdir.mkdir(parents=True, exist_ok=True)
    written: Dict[str, List[str]] = {}
    for n in (5, 6, 7):
        title = f"plasma -- {n} sampled steps + neutral grey"
        fig, hexes = _swatch_sheet(n, title)
        stem = outdir / f"plasma_{n}color_plusgrey"
        fig.savefig(stem.with_suffix(".svg"), bbox_inches="tight")
        fig.savefig(stem.with_suffix(".pdf"), bbox_inches="tight")
        plt.close(fig)
        written[stem.name] = hexes
    return written


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.split("\n\n")[1])
    parser.add_argument(
        "--outdir",
        type=Path,
        default=REPO_ROOT / "results" / "figures" / "palette",
        help="Directory for the regenerated swatch sheets.",
    )
    args = parser.parse_args()

    written = write_reference_sheets(args.outdir)
    for name, hexes in written.items():
        print(f"{name}: {', '.join(hexes)}")
    print(f"\nidentity steps (n=4): {', '.join(plasma_middle_colors())}")
    print(f"wrote {len(written) * 2} files to {args.outdir}")


if __name__ == "__main__":
    main()
