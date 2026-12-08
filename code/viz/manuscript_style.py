"""Shared print typography, captions, and exports for assembled manuscript figures."""
from __future__ import annotations

import hashlib
import json
from pathlib import Path
import re

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib import font_manager
from matplotlib.text import Text

ROOT = Path(__file__).resolve().parents[2]
OUT = ROOT / "results/manuscript_figures"
INPUTS = ROOT / "data/viz/manuscript"
FONT_SIZE = 8
PANEL_SIZE = 16
PAGE = (8.5, 11)
PANEL_REFERENCE = re.compile(r"(\([A-Z](?:(?:[–-]|,\s*)[A-Z])*\))")


def style_axes(ax, grid="both"):
    """Apply the manuscript spine and optional grid styling to an existing axis."""
    for spine in ax.spines.values():
        spine.set_visible(True)
        spine.set_color("black")
        spine.set_linewidth(0.65)
    if grid:
        ax.grid(axis=grid, color="#ECECEC", lw=0.5)
    ax.set_axisbelow(True)


def draw_interval(ax, low, point, high, y, color, gid, *, marker="o", half_height=None):
    """Draw a capped confidence band and its point estimate on a horizontal axis."""
    if half_height is None:
        # Match the physical height of the bands across Figure 5 and its schematic.
        ymin, ymax = ax.get_ylim()
        half_height = (.17 * 1.65 / 5) * abs(ymax - ymin) / (
            ax.get_position().height * ax.figure.get_figheight())
    ax.add_patch(plt.Rectangle((low, y - half_height), high - low, 2 * half_height,
                               color=color, alpha=.30, lw=0, gid=gid))
    ax.vlines([low, high], y - half_height, y + half_height, color=color, lw=.8)
    ax.plot(point, y, marker, ms=4.5, color=color, mec="white", mew=.65, gid=gid+"-point")


def paired_ci_label(lower, upper):
    """Format AP difference bounds while preserving the sign of near-zero limits."""
    def bound(value):
        text = f"{value:.3f}"
        if value and float(text) == 0:
            text = f"{value:.2g}"
        return text.replace("-", "−")

    return f"[{bound(lower)}, {bound(upper)}]"


def configure(font_dir=None):
    """Register Arial font files, configure Matplotlib and return the selected font paths."""
    font_dir = Path(font_dir) if font_dir else ROOT / "scratch/figure5_review/arial"
    if font_dir.exists():
        for path in font_dir.iterdir():
            if path.suffix.lower() == ".ttf":
                font_manager.fontManager.addfont(path)
    fonts = {}
    for style, weight in (("normal", "normal"), ("italic", "normal"),
                          ("normal", "bold"), ("italic", "bold")):
        prop = font_manager.FontProperties(family="Arial", style=style, weight=weight)
        fonts[f"{weight}_{style}"] = font_manager.findfont(prop, fallback_to_default=False)
    plt.rcParams.update({
        "font.family": "Arial", "font.size": FONT_SIZE,
        "axes.labelsize": FONT_SIZE, "axes.titlesize": FONT_SIZE,
        "xtick.labelsize": FONT_SIZE, "ytick.labelsize": FONT_SIZE,
        "legend.fontsize": FONT_SIZE, "legend.title_fontsize": FONT_SIZE,
        "svg.fonttype": "none", "pdf.fonttype": 42,
        "axes.linewidth": .65, "xtick.major.width": .65, "ytick.major.width": .65,
        "savefig.facecolor": "white", "mathtext.fontset": "custom",
        "mathtext.rm": "Arial", "mathtext.it": "Arial:italic",
        "mathtext.bf": "Arial:bold", "mathtext.cal": "Arial:italic",
    })
    return fonts


def normalize(fig, embedded=()):
    """Normalize external labels; allow explicitly identified internal artwork text."""
    embedded = set(embedded)
    for text in fig.findobj(Text):
        if text in embedded or (text.get_gid() or "").startswith("embedded-"):
            continue
        text.set_fontfamily("Arial")
        text.set_fontsize(PANEL_SIZE if (text.get_gid() or "").startswith("panel-") else FONT_SIZE)


def _wrap_lines(words, limit, measure):
    lines, line = [], ""
    for word in words:
        candidate = f"{line} {word}".strip()
        if line and measure(candidate) > limit:
            lines.append(line)
            line = word
        else:
            line = candidate
    if line:
        lines.append(line)
    return lines


def wrap_text(fig, value, width_inches, size=FONT_SIZE, weight="normal"):
    """Wrap by rendered Arial width rather than an approximate character count."""
    fig.canvas.draw()
    renderer = fig.canvas.get_renderer()
    prop = font_manager.FontProperties(family="Arial", size=size, weight=weight)
    return "\n".join(_wrap_lines(
        value.split(), width_inches * fig.dpi,
        lambda line: renderer.get_text_width_height_descent(line, prop, False)[0]))


def draw_caption_body(fig, value, x, y, width_inches, *, linespacing=1.15):
    """Draw caption prose with bold panel references in editable text runs."""
    value = PANEL_REFERENCE.sub(lambda m: m[0] + " " if value[m.end():m.end()+1].isalnum() else m[0], value)
    if not PANEL_REFERENCE.search(value):
        fig.text(x, y, wrap_text(fig, value, width_inches), va="top",
                 fontsize=FONT_SIZE, linespacing=linespacing, gid="caption-body")
        return

    fig.canvas.draw()
    renderer = fig.canvas.get_renderer()
    props = [font_manager.FontProperties(family="Arial", size=FONT_SIZE, weight=weight)
             for weight in ("normal", "bold")]

    def runs(line):
        for index, run in enumerate(PANEL_REFERENCE.split(line)):
            if run:
                prop = props[index % 2]
                width, _, _ = renderer.get_text_width_height_descent(run, prop, False)
                yield run, prop, width

    # A reference such as (A, B) is one unit for wrapping.
    normalized = " ".join(value.split())
    joined = PANEL_REFERENCE.sub(lambda match: match[0].replace(" ", "\u00a0"), normalized)
    lines = _wrap_lines(joined.split(" "), width_inches * fig.dpi,
                        lambda line: sum(width for _, _, width in runs(line.replace("\u00a0", " "))))
    _, height, descent = renderer.get_text_width_height_descent("lp", props[0], False)
    ascent = height - descent
    baseline = y - ascent / fig.bbox.height
    step = (ascent * linespacing + descent) / fig.bbox.height
    for i, line in enumerate(lines):
        left = x
        for j, (run, prop, width) in enumerate(runs(line.replace("\u00a0", " "))):
            # SVG renderers collapse leading spaces in independently positioned text runs.
            if run.startswith(" "):
                space_width, _, _ = renderer.get_text_width_height_descent(" ", prop, False)
                left += space_width / fig.bbox.width
                width -= space_width
                run = run[1:]
            fig.text(left, baseline - i * step, run, va="baseline", fontproperties=prop,
                     parse_math=False, gid=f"caption-body-{i + 1}-{j + 1}")
            left += width / fig.bbox.width


def caption(fig, number, title, body, top=1.35, prefix="Figure"):
    """Lay out the caption within the page and return its complete plain text."""
    if str(number).startswith("S") and str(number)[1:].isdigit():
        prefix, number = "Supplementary Figure", str(number)[1:]
    heading = f"{prefix} {number}: {title.rstrip('.')}."
    fig.text(.45 / 8.5, top / 11, heading, va="top", fontweight="bold",
             fontsize=FONT_SIZE, gid="caption-title")
    draw_caption_body(fig, body, .45 / 8.5, (top - .17) / 11, 7.6)
    return heading + " " + body


def validate(fig):
    """Check the rendered figure against the manuscript typography rules."""
    fig.canvas.draw()
    renderer = fig.canvas.get_renderer()
    outside_ticks = set()
    for ax in fig.axes:
        for axis in (ax.xaxis, ax.yaxis):
            lo, hi = sorted(axis.get_view_interval())
            for tick in axis.get_major_ticks() + axis.get_minor_ticks():
                if not lo - 1e-10 <= tick.get_loc() <= hi + 1e-10:
                    outside_ticks.update((tick.label1, tick.label2))
    for text in fig.findobj(Text):
        if not text.get_text() or not text.get_visible() or text in outside_ticks:
            continue
        internal = (text.get_gid() or "").startswith("embedded-")
        if not internal:
            assert text.get_fontfamily() == ["Arial"], text.get_text()
            expected = PANEL_SIZE if (text.get_gid() or "").startswith("panel-") else FONT_SIZE
            assert text.get_fontsize() == expected, (text.get_text(), text.get_fontsize())
        # Ignore ticks that Matplotlib creates beyond the displayed limits.
        if text.axes is not None and text not in text.axes.texts and not text.get_in_layout():
            continue
        box = text.get_window_extent(renderer)
        if box.x0 < -1 or box.y0 < -1 or box.x1 > fig.bbox.x1 + 1 or box.y1 > fig.bbox.y1 + 1:
            raise ValueError(f"Text outside page: {text.get_text()}")


def source_name(path):
    """Return a repository-relative source path when possible."""
    path = Path(path).resolve()
    return str(path.relative_to(ROOT) if path.is_relative_to(ROOT) else path)


def save(fig, path, metadata, caption_text, sources=(), dpi=300):
    """Export the figure and companion metadata, caption and source checksums."""
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    normalize(fig)
    validate(fig)
    for ext in (".pdf", ".svg", ".png"):
        fig.savefig(path.with_suffix(ext), dpi=dpi)
    metadata.update(page_inches=PAGE, font_family="Arial", external_font_size_pt=FONT_SIZE,
                    panel_letter_size_pt=PANEL_SIZE, caption=caption_text,
                    source_sha256={source_name(p): hashlib.sha256(Path(p).read_bytes()).hexdigest()
                                   for p in sources})
    path.with_suffix(".json").write_text(json.dumps(metadata, indent=2) + "\n")
    path.with_suffix(".caption.txt").write_text(caption_text + "\n")
    plt.close(fig)
    print(f"Wrote {source_name(path)}")
