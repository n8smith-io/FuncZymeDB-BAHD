"""Rebuild original manuscript plots from frozen, editable drawing primitives.

Bars are recovered as integer measurements and replotted. Tree, network,
scatter, and assay paths retain the author's layout and geometry. These are
individual vector paths, not screenshots or cropped full-page PDFs. Original
raster heatmap/spectrum assets retain their original resolution.
"""
from __future__ import annotations

import argparse
import json
import math
import re
from pathlib import Path

import matplotlib.pyplot as plt
from matplotlib.lines import Line2D
from matplotlib.patches import Patch, PathPatch
from matplotlib.path import Path as MplPath
import numpy as np
import pandas as pd

import manuscript_style as S


def inside(point, rect):
    x, y = point
    return rect[0] <= x <= rect[2] and rect[1] <= y <= rect[3]


def center(rect):
    return ((rect[0] + rect[2]) / 2, (rect[1] + rect[3]) / 2)


def path_from_items(drawing):
    verts, codes, current = [], [], None
    for item in drawing["items"]:
        op, *pts = item
        if op == "re":
            x0, y0, x1, y1 = pts[0]
            rect = [(x0, y0), (x1, y0), (x1, y1), (x0, y1), (x0, y0)]
            verts.extend(rect)
            codes.extend([MplPath.MOVETO, *([MplPath.LINETO] * 3), MplPath.CLOSEPOLY])
            current = None
        elif op == "qu":
            ul, ur, ll, lr = pts[0]
            verts.extend([ul, ur, lr, ll, ul])
            codes.extend([MplPath.MOVETO, *([MplPath.LINETO] * 3), MplPath.CLOSEPOLY])
            current = None
        elif op in ("l", "c"):
            if current is None or not np.allclose(current, pts[0], atol=1e-4):
                verts.append(pts[0])
                codes.append(MplPath.MOVETO)
            verts.extend(pts[1:])
            codes.extend([MplPath.LINETO if op == "l" else MplPath.CURVE4] * (len(pts) - 1))
            current = pts[-1]
        else:
            raise ValueError(f"Unrecognized PDF drawing primitive: {op}")
    if drawing["closePath"] and current is not None:
        verts.append(current)
        codes.append(MplPath.CLOSEPOLY)
    return MplPath(verts, codes)


def scene(fig, data, crop, rect, *, embedded_regions=(), omit_text=False, skip_text=None):
    """Map original vector coordinates into a panel, rebuilding editable text."""
    x, y, w, h = rect
    ax = fig.add_axes([x / 8.5, y / 11, w / 8.5, h / 11])
    ax.set(xlim=(crop[0], crop[2]), ylim=(crop[3], crop[1]))
    ax.axis("off")
    scale = min(w * 72 / (crop[2] - crop[0]), h * 72 / (crop[3] - crop[1]))
    for d in data["drawings"]:
        r = d["rect"]
        if r[2] < crop[0] or r[0] > crop[2] or r[3] < crop[1] or r[1] > crop[3]:
            continue
        patch = PathPatch(path_from_items(d),
                          facecolor=d["fill"] if d["fill"] is not None else "none",
                          edgecolor=d["color"] if d["color"] is not None else "none",
                          linewidth=(d["width"] or 0) * scale, capstyle="butt", joinstyle="round",
                          alpha=d["fill_opacity"] if d["fill"] is not None else d["stroke_opacity"],
                          clip_on=True)
        # The published heatmap has raster cells under vector grid lines.
        white_background = d["fill"] is not None and min(d["fill"]) > .99 and (r[2] - r[0]) * (r[3] - r[1]) > 900
        patch.set_zorder(0 if white_background else 2)
        if d["dashes"] and d["dashes"] != "[] 0":
            dash = re.search(r"\[([^]]+)\]", d["dashes"])
            if dash:
                values = [float(v) * scale for v in dash[1].split()]
                if values and any(values):
                    patch.set_linestyle((0, values))
        ax.add_patch(patch)
    for asset in data["images"]:
        if inside(center(asset["bbox"]), crop):
            left, top, right, bottom = asset["bbox"]
            ax.imshow(plt.imread(S.INPUTS / asset["file"]), extent=(left, right, bottom, top),
                      aspect="auto", interpolation="none",
                      zorder=1 if data["figure"] == 2 else 3)
    if omit_text:
        return ax
    for text_index, t in enumerate(data["text"]):
        if not inside(center(t["bbox"]), crop) or (t["bbox"][1] < 30 and len(t["text"].strip()) > 3):
            continue
        if skip_text and skip_text(t):
            continue
        value = t["text"].strip()
        if not value:
            continue
        panel = bool(re.fullmatch(r"[A-I]\.", value))
        internal = any(inside(center(t["bbox"]), r) for r in embedded_regions) and not panel
        rotation = math.degrees(math.atan2(-t["direction"][1], t["direction"][0]))
        tx, ty = t["origin"]
        ha, va = "left", "baseline"
        # Anchor right-justified row labels and numbers at their original ends.
        if abs(rotation) < .1 and (len(value) < 5 or
                                  abs(t["bbox"][2] - 148.38) < .1):
            tx, ha = t["bbox"][2], "right"
        color = "#" + f"{t['color']:06x}"
        artist = ax.text(tx, ty, value.rstrip(".") if panel else value,
                         fontsize=16 if panel else (t["size"] * scale if internal else 8),
                         fontfamily="Arial", fontweight="bold" if panel or t["flags"] & 16 else "normal",
                         fontstyle="italic" if panel or t["flags"] & 2 else "normal",
                         ha=ha, va=va, rotation=rotation, rotation_mode="anchor",
                         color=color, clip_on=False, zorder=5,
                         gid=("panel-" + value[0] if panel else
                              f"embedded-{len(fig.axes)}-{text_index}" if internal else
                              f"reference-label-{len(fig.axes)}-{text_index}"))
    return ax


def figure1_table(data):
    """Recover integer bar segments and the original category order."""
    records = []
    for panel, bounds, width, scale in (("A", (40, 144, 570, 288), (4, 11), 3.5796),
                                        ("B", (60, 380, 555, 548), (7, 7.4), 2.77265)):
        rects = []
        for d in data["drawings"]:
            x0, y0, x1, y1 = d["rect"]
            if (d["fill"] is not None and len(d["items"]) == 1 and d["items"][0][0] == "re"
                    and width[0] <= x1 - x0 <= width[1] and inside(center(d["rect"]), bounds)):
                if panel == "A" and not (4.6 < x1 - x0 < 5.1 or 9.6 < x1 - x0 < 10.1):
                    continue
                rects.append(d)
        groups = {}
        for d in rects:
            cx = center(d["rect"])[0]
            key = next((k for k in groups if abs(k - cx) < .05), cx)
            groups.setdefault(key, []).append(d)
        if panel == "A":
            labels = ["Non-Phytozome Dicot (unique)", "Non-Phytozome Dicot (redundant)",
                      "Non-Phytozome Dicot (no sequence)", "Non-Phytozome Other", "Non-Phytozome Monocot"]
            names = [t for t in data["text"] if t["direction"][1] < -.1
                     and 290 < t["origin"][1] < 355 and "Phytozome" not in t["text"]
                     and t["text"] not in ("Dicot", "Other", "Monocot")]
            labels += [t["text"] for t in sorted(names, key=lambda t: t["bbox"][2])]
        else:
            labels = [t["text"] for t in sorted(
                [t for t in data["text"] if t["direction"][1] < -.1 and t["direction"][0] > .5
                 and 548 < t["origin"][1] < 642], key=lambda t: t["bbox"][2])]
        assert len(groups) == len(labels), (panel, len(groups), len(labels))
        for i, ((cx, segments), label) in enumerate(zip(sorted(groups.items()), labels)):
            for d in sorted(segments, key=lambda d: -d["rect"][3]):
                x0, y0, x1, y1 = d["rect"]
                count = round((y1 - y0) / scale)
                if panel == "A" and i == 0:
                    count = 169  # source bar spans the explicit 40-to-160 axis break
                color = d["fill"]
                bucket = "no_sequence" if min(color) > .99 else "redundant" if max(color) - min(color) < .01 and color[0] > .5 else "sequenced"
                records.append(dict(panel=panel, order=i, category=label, count=count, bucket=bucket,
                                    color=matplotlib_color(color), source_center_x=cx))
    return pd.DataFrame(records)


def matplotlib_color(color):
    from matplotlib.colors import to_hex
    return to_hex(color)


def draw_figure1(fig, data, output):
    table = figure1_table(data)
    table.to_csv(output.with_name(output.stem + "_bars.tsv"), sep="\t", index=False)
    a = table[table.panel.eq("A")]
    ax = fig.add_axes([.80 / 8.5, 7.20 / 11, 7.25 / 8.5, 2.12 / 11])
    top = fig.add_axes([.80 / 8.5, 9.40 / 11, 7.25 / 8.5, .52 / 11], sharex=ax)
    labels, ticks = [], []
    for order, group in a.groupby("order", sort=True):
        x = order * .93
        if order > 4:
            x += .8
        baseline = 0
        for row in group.itertuples():
            for target in (ax, top):
                target.bar(x, row.count, bottom=baseline, color=row.color,
                           edgecolor="black", linewidth=.65, width=.35 if order < 3 else .55)
            baseline += row.count
        (top if baseline > 40 else ax).text(x, baseline + (1 if baseline > 40 else .7), str(baseline),
                                           ha="center", va="bottom")
        if order == 1:
            ticks.append(.93)
            labels.append("Non-Phytozome\nDicot")
        elif order >= 3:
            ticks.append(x)
            labels.append(group.iloc[0].category.replace("Non-Phytozome ", "Non-Phytozome\n"))
    ax.set(ylim=(0, 40), ylabel="Enzyme Entry Count", xlim=(-.6, x + .6))
    top.set_ylim(160, 172)
    top.set_yticks([160, 170])
    ax.set_yticks([0, 10, 20, 30, 40])
    ax.set_xticks(ticks, labels, rotation=40, ha="right", rotation_mode="anchor")
    top.tick_params(axis="x", bottom=False, labelbottom=False)
    for target in (ax, top):
        target.spines[["top", "right"]].set_visible(False)
        target.axvline(4.6, color="#bdbdbd", lw=.7, ls="--")
        target.tick_params(length=2)
    top.spines["bottom"].set_visible(False)
    for target, y in ((ax, 1), (top, 0)):
        target.plot([-.006, .006], [y - .018, y + .018], transform=target.transAxes,
                    color="black", lw=.65, clip_on=False)
    top.text(.04, .85, "Non-Phytozome", color="#888888", transform=top.transAxes)
    top.text(.24, .85, "Phytozome 14 species (>1 entry)", color="#888888", transform=top.transAxes)
    top.legend(handles=[Patch(facecolor=c, edgecolor="black", label=l) for c, l in
                        [("#cb4777", "Dicot Unique"), ("#f89540", "Monocot Unique"),
                         ("#7e03a7", "Other Unique"), ("#bdbdbd", "Redundant Sequence"),
                         ("white", "No Sequence")]], loc="upper right", frameon=False,
               handlelength=1, handletextpad=.4, labelspacing=.2, borderaxespad=0)
    b = table[table.panel.eq("B")]
    # Bring B toward A while retaining clearance below A's rotated labels.
    ax = fig.add_axes([.80 / 8.5, 3.55 / 11, 7.25 / 8.5, 2.55 / 11])
    labels, xs = [], []
    for order, group in b.groupby("order", sort=True):
        x = order + (1 if order >= 2 else 0)
        baseline = 0
        for row in group.itertuples():
            ax.bar(x, row.count, bottom=baseline, color=row.color, edgecolor="black", lw=.65, width=.65)
            baseline += row.count
        ax.text(x, baseline + .8, str(baseline), ha="center", va="bottom")
        # Original horizontal class-break segments, recovered in integer units.
        cx = group.iloc[0].source_center_x
        for d in data["drawings"]:
            x0, y0, x1, y1 = d["rect"]
            if abs((x0 + x1) / 2 - cx) < .2 and 6 < x1 - x0 < 8 and abs(y1 - y0) < .01 and 380 < y0 < 548:
                value = round((547.768 - y0) / 2.77265)
                if 0 < value < baseline:
                    ax.plot([x - .325, x + .325], [value, value], color="black", lw=.4)
        xs.append(x)
        labels.append(group.iloc[0].category)
    ax.set(ylim=(0, 66), xlim=(-1, x + 1), ylabel="Unique Compound Count")
    ax.set_xticks(xs, labels, rotation=48, ha="right", rotation_mode="anchor")
    ax.spines[["top", "right"]].set_visible(False)
    ax.axvline(2, color="#bdbdbd", ls="--", lw=.7)
    ax.legend(handles=[Patch(facecolor="#f90606", edgecolor="black", label="Associated with a sequenced BAHD (various colors)"),
                       Patch(facecolor="white", edgecolor="black", label="No sequenced BAHD association"),
                       Patch(facecolor="#bdbdbd", edgecolor="black", label="Unclassified (NPClassifier)"),
                       Line2D([], [], color="black", lw=.6, label="Class boundaries within a superclass")],
              loc="upper right", frameon=False, handlelength=1.1, labelspacing=.3)
    for label, y in (("A", 10.3), ("B", 6.45)):
        fig.text(.30 / 8.5, y / 11, label, fontsize=16, fontweight="bold", fontstyle="italic", gid="panel-" + label)
    return {"bar_segments": len(table), "bar_table": output.stem + "_bars.tsv",
            "layout_inches": {"panel_b_bottom": 3.55, "caption_top": 1.85},
            "sequence_total_non_phytozome_dicot": 169, "bar_data": "Integer counts recovered from original vector bar heights and source total labels."}


def draw_figure2(fig, data, output):
    scene(fig, data, (10, 22, 580, 350), (.15, 4.95, 8.05, 5.70))
    # Keep the authored graph layout and tiny donor names; rebuild its external
    # legend in two columns so every entry is legible at the shared print size.
    scene(fig, data, (30, 350, 423, 645), (.35, 1.80, 4.00, 2.95),
          embedded_regions=((30, 350, 423, 645),))
    legend = [t for t in data["text"] if t["bbox"][0] > 445 and 345 < t["bbox"][1] < 640]
    handles = []
    for t in sorted(legend, key=lambda t: t["bbox"][1]):
        cy = center(t["bbox"])[1]
        candidates = [d for d in data["drawings"] if d["fill"] is not None
                      and 430 < center(d["rect"])[0] < 444
                      and abs(center(d["rect"])[1] - cy) < 10
                      and 2 < d["rect"][2] - d["rect"][0] < 12]
        d = min(candidates, key=lambda d: abs(center(d["rect"])[1] - cy))
        handles.append((t["text"], d["fill"]))
    assert len(handles) >= 30
    for column, entries in enumerate((handles[:18], handles[18:])):
        y = 4.68
        for label, color in entries:
            wrapped = S.wrap_text(fig, label, 1.58)
            x = 4.55 + column * 1.91
            fig.add_artist(Line2D([x / 8.5], [(y - .045) / 11], marker="o", markersize=5,
                                  markerfacecolor=color, markeredgecolor="black", lw=0,
                                  transform=fig.transFigure))
            fig.text((x + .10) / 8.5, y / 11, wrapped, va="top", linespacing=1.0)
            y -= .125 * (wrapped.count("\n") + 1)
    fig.text(.30 / 8.5, 4.85 / 11, "B", fontsize=16, fontweight="bold", fontstyle="italic", gid="panel-B")
    return {"heatmap": "Original raster heatmap retained without estimating integer counts from JPEG colors.",
            "network": "Original editable vector edges, node positions, areas, and small internal labels retained.",
            "legend": "Original entries, reflowed into two columns at 8 pt Arial."}


def draw_figure4(fig, data, output):
    scene(fig, data, (78, 54, 305, 321), (.55, 6.65, 3.95, 3.90),
          embedded_regions=((175, 164, 300, 317),))
    # The frozen colorbar uses fractions; display its range as percentages.
    colorbar_ticks = [t for t in data["text"]
                     if 513 < t["bbox"][0] < 515 and 119 < t["bbox"][1] < 270]
    ax = scene(fig, data, (315, 54, 526, 321), (4.65, 6.65, 3.20, 3.90),
               skip_text=lambda t: t in colorbar_ticks)
    for t in colorbar_ticks:
        ax.text(t["bbox"][2], t["origin"][1], f"{float(t['text']) * 100:.0f}",
                ha="right", va="baseline", clip_on=False, zorder=5)
    ax.text(542, 198.2, "% characterized", rotation=90,
            ha="center", va="center", clip_on=False, zorder=5)
    for crop, rect in zip(((83, 332, 283, 454), (310, 328, 509, 449),
                           (86, 459, 286, 582), (310, 459, 510, 582)),
                          ((.65, 4.30, 3.10, 1.90), (4.60, 4.30, 3.10, 1.90),
                           (.65, 2.15, 3.10, 1.90), (4.60, 2.15, 3.10, 1.90))):
        scene(fig, data, crop, rect)
    records = []
    for d in data["drawings"]:
        x0, y0, x1, y1 = d["rect"]
        if (d["fill"] is not None and len(d["items"]) == 1 and d["items"][0][0] == "re"
                and 8 < y1 - y0 < 9 and 106 < x0 < 273 and 80 < y0 < 310):
            records.append(dict(source_y=(y0 + y1) / 2, left_count=round((x0 - 106.823) / .81467),
                                count=round((x1 - x0) / .81467), color=matplotlib_color(d["fill"])))
    pd.DataFrame(records).to_csv(output.with_name(output.stem + "_og_bar_segments.tsv"), sep="\t", index=False)
    dots = []
    for d in data["drawings"]:
        x0, y0, x1, y1 = d["rect"]
        if d["fill"] is not None and 0 < x1 - x0 < 15 and abs((x1 - x0) - (y1 - y0)) < .03 and inside(center(d["rect"]), (343.5, 77, 498, 318.5)):
            if abs((x0 + x1) / 2 - 432.6443) < .01 and any(abs((y0 + y1) / 2 - cy) < .01 for cy in (297.2359, 306.9217)):
                continue  # Legend swatches are not OG observations.
            dots.append(dict(mean_pairwise_identity=((x0 + x1) / 2 - 343.5601) / (497.7231 - 343.5601),
                             source_y=(y0 + y1) / 2, diameter_source_pt=x1 - x0,
                             color=matplotlib_color(d["fill"])))
    pd.DataFrame(dots).to_csv(output.with_name(output.stem + "_plotted_og_points.tsv"), sep="\t", index=False)
    return {"orthogroup_bar_segments": len(records), "plotted_og_points": len(dots),
            "values": "Original plotted measurements, including the original OG lineage assignments and marker packing.",
            "assays": "Original measured vector trace geometry and original raster spectrum insets; no trace digitization or synthetic peaks.",
            "tree": "Original vector cladogram and internal typography retained."}


def main(number):
    parser = argparse.ArgumentParser(description=f"Recreate manuscript Figure {number} from frozen original measurements/artwork.")
    parser.add_argument("--output", type=Path, default=S.OUT / f"figure{number}.pdf")
    parser.add_argument("--font-dir", type=Path)
    parser.add_argument("--dpi", type=int, default=300)
    args = parser.parse_args()
    source = S.INPUTS / f"figure{number}_reference.json"
    if not source.exists():
        raise SystemExit("Missing reference snapshot; run code/viz/prepare_manuscript_reference.py first.")
    data = json.loads(source.read_text())
    fonts = S.configure(args.font_dir)
    args.output.parent.mkdir(parents=True, exist_ok=True)
    fig = plt.figure(figsize=S.PAGE)
    metadata = {1: draw_figure1, 2: draw_figure2, 4: draw_figure4}[number](fig, data, args.output)
    original = re.sub(r"\s+", " ", data["original_caption"]).strip()
    match = re.match(r"Figure \d+: (.*?)\. (.*)", original)
    if not match:
        raise ValueError("Cannot separate original caption heading and body")
    title, body = match.groups()
    caption_top = {1: 1.85, 4: 1.45}.get(number, 1.35)
    caption = S.caption(fig, number, title, body, top=caption_top)
    metadata.update(figure=number, font_files=fonts, original_pdf=data["source_pdf"],
                    original_pdf_sha256=data["source_pdf_sha256"], original_page=data["page"],
                    recreation="Original published measurements and authored geometry; external typography and caption layout standardized.")
    S.save(fig, args.output, metadata, caption,
           sources=[source, Path(__file__), Path(S.__file__),
                    *[S.INPUTS / image["file"] for image in data["images"]]], dpi=args.dpi)
