#!/usr/bin/env python3
"""Visualize palette colors, preview chosen category colors, and export selections.

This is the provenance tool for `data/viz/color_choices.json`, the tracked
pathway/superclass assignment that `code/viz/palette.py` serves to every figure.
It anchors each chemical family to a hue (terpenoids yellow, alkaloids magenta,
flavonoids red, phenyl* green, fatty* blue), then spreads the members of each
family apart under a delta-E floor.

The search is seeded but not convergent, so a rerun proposes a *different*
acceptable assignment rather than reproducing the tracked one. That is why the
JSON is tracked as an input and why `--choices-json` defaults to a candidate
path under results/: recolouring every categorical figure in the manuscript
should be a deliberate act, not the side effect of running this script.

Usage:
    python code/viz/color_palette.py \
        -c results/figures/shared/palette/selected_colors.png \
        -p results/figures/shared/palette/palette.png \
        --optimize-colors \
        --min-delta-e 30 \
        --min-delta-e-black 20

Adopt a proposal by passing `-j data/viz/color_choices.json` explicitly.
"""

from __future__ import annotations

import json
from functools import lru_cache
from pathlib import Path

import colorsys
import matplotlib.colors as mcolors
import matplotlib.pyplot as plt
import numpy as np


SPECIAL_GRAY_HEX = "#bdbdbd"
UNCLASSIFIED_HEX = "#636363"
SPECIAL_CODES = {SPECIAL_GRAY_HEX.lower(), UNCLASSIFIED_HEX.lower()}
AUTO_CODE = "auto"
PATHWAY_SUFFIX = " (p)"
ANCHOR_KEYWORDS = [
    ("terpenoid", "#ffff00"),  # pure yellow
    ("alkaloid", "#ff00ff"),   # pure magenta
    ("flavonoid", "#ff0000"),  # pure red
    ("phen", "#00ff00"),       # pure green
    ("fatty", "#0000ff"),      # pure blue
]

RANKED_LABELS = [
    "Flavonoids",
    "Fatty acyls",
    "Phenylpropanoids (C6-C3)",
    "Shikimates and Phenylpropanoids (p)",
    "Small peptides",
    "Triterpenoids",
    "Phenolic acids (C6-C1)",
    "Tryptophan alkaloids",
    "Tyrosine alkaloids",
    "Monoterpenoids",
    "Diterpenoids",
    "Fatty Acids and Conjugates",
    "Isoflavonoids",
    "Phenylethanoids (C6-C2)",
    "Steroids",
    "Ornithine alkaloids",
    "Saccharides",
    "Pseudoalkaloids",
    "Terpenoids (p)",
    "Fatty acids (p)",
    "Lysine alkaloids",
    "Naphthalenes",
    "Coumarins",
    "Phenanthrenoids",
    "Polyketides (p)",
    "Amino acid glycosides",
]

SPECIAL_GRAY_LABELS = [
    "Amino acid glycosides",
    "Amino acids and Peptides (p)",
    "Cyclic polyketides",
    "Diarylheptanoids",
    "Fatty esters",
    "Lignans",
    "Polyols",
    "Sesquiterpenoids",
    "Stilbenoids",
]

UNCLASSIFIED_LABEL = "Unclassified"


def _strip_pathway_suffix(label: str) -> tuple[str, bool]:
    if label.endswith(PATHWAY_SUFFIX):
        return label[: -len(PATHWAY_SUFFIX)], True
    return label, False


def _build_ranked_choices() -> tuple[list[tuple[str, str]], list[tuple[str, str]]]:
    ranked = list(RANKED_LABELS)
    for label in SPECIAL_GRAY_LABELS:
        if label not in ranked:
            ranked.append(label)
    ranked.append(UNCLASSIFIED_LABEL)

    special_labels = {_strip_pathway_suffix(label)[0] for label in SPECIAL_GRAY_LABELS}
    seen: set[tuple[str, bool]] = set()
    pathways: list[tuple[str, str]] = []
    superclasses: list[tuple[str, str]] = []

    for raw_label in ranked:
        label, is_pathway = _strip_pathway_suffix(raw_label)
        key = (label, is_pathway)
        if key in seen:
            continue
        seen.add(key)
        if label == UNCLASSIFIED_LABEL:
            code = UNCLASSIFIED_HEX
        elif label in special_labels:
            code = SPECIAL_GRAY_HEX
        else:
            code = AUTO_CODE
        target = pathways if is_pathway else superclasses
        target.append((label, code))

    return pathways, superclasses


PATHWAY_COLOR_CHOICES, SUPERCLASS_COLOR_CHOICES = _build_ranked_choices()


def generate_candidate_colors(n_needed: int) -> list[str]:
    """Generate a pool of candidate colors (hex) for optimization."""
    hue_steps = max(36, n_needed * 4)
    hues = np.linspace(0.0, 1.0, hue_steps, endpoint=False)
    lightness_levels = (0.3, 0.4, 0.5, 0.6, 0.7)
    saturation_levels = (0.65, 0.8, 0.95)
    colors: list[str] = []
    for lightness in lightness_levels:
        for saturation in saturation_levels:
            for hue in hues:
                rgb = colorsys.hls_to_rgb(float(hue), lightness, saturation)
                colors.append(mcolors.to_hex(rgb))
    return colors


def select_distinct_colors(
    count: int,
    min_delta_e: float,
    min_delta_e_black: float,
    seed: int = 1,
) -> list[str]:
    """Pick colors to maximize delta E distance, anchored by black."""
    if count <= 0:
        return []

    anchor_hexes = {mcolors.to_hex(color) for _, color in ANCHOR_KEYWORDS}
    black_lab = srgb_to_lab((0.0, 0.0, 0.0))
    candidates = []
    for hex_color in generate_candidate_colors(count):
        if hex_color.lower() in SPECIAL_CODES or hex_color in anchor_hexes:
            continue
        cand_lab = srgb_to_lab(mcolors.to_rgb(hex_color))
        if delta_e_cie76(cand_lab, black_lab) < min_delta_e_black:
            continue
        candidates.append(hex_color)
    if len(candidates) < count:
        raise ValueError("Not enough candidate colors to satisfy requested count.")

    candidate_labs = {hex_color: srgb_to_lab(mcolors.to_rgb(hex_color)) for hex_color in candidates}

    def greedy_pick(order: list[str], rng: np.random.Generator) -> list[str] | None:
        remaining = list(order)
        rng.shuffle(remaining)
        selected: list[str] = []
        selected_labs: list[tuple[float, float, float]] = []
        while len(selected) < count:
            best_hex = None
            best_min_dist = -1.0
            for hex_color in remaining:
                lab = candidate_labs[hex_color]
                if selected_labs:
                    min_dist = min(delta_e_cie76(lab, existing) for existing in selected_labs)
                    if min_dist < min_delta_e:
                        continue
                else:
                    min_dist = float("inf")
                if min_dist > best_min_dist:
                    best_min_dist = min_dist
                    best_hex = hex_color
            if best_hex is None:
                return None
            selected.append(best_hex)
            selected_labs.append(candidate_labs[best_hex])
            remaining.remove(best_hex)
        return selected

    best_selection: list[str] | None = None
    best_min_pair = -1.0
    attempts = 40
    for attempt in range(attempts):
        rng = np.random.default_rng(seed + attempt)
        selection = greedy_pick(candidates, rng)
        if selection is None:
            continue
        min_pair = min(
            delta_e_cie76(srgb_to_lab(mcolors.to_rgb(a)), srgb_to_lab(mcolors.to_rgb(b)))
            for idx, a in enumerate(selection)
            for b in selection[idx + 1 :]
        )
        if min_pair >= min_delta_e:
            return selection
        if min_pair > best_min_pair:
            best_min_pair = min_pair
            best_selection = selection

    raise ValueError(
        "Could not generate enough distinct colors "
        f"(needed {count}). Best minimum delta E achieved was {best_min_pair:.2f}. "
        "Try lowering --min-delta-e or --min-delta-e-black."
    )

    if selected:
        min_pair = min(
            delta_e_cie76(srgb_to_lab(mcolors.to_rgb(a)), srgb_to_lab(mcolors.to_rgb(b)))
            for idx, a in enumerate(selected)
            for b in selected[idx + 1 :]
        )
        if min_pair < min_delta_e:
            print(
                f"Warning: minimum delta E among generated colors is {min_pair:.2f} "
                f"(target {min_delta_e:.2f})."
            )

    return selected


def normalize_entry(entry: tuple[str, str] | tuple[str, str, str]) -> tuple[str, str, str]:
    """Return (label, code, hex) for either 2- or 3-field entries."""
    if len(entry) == 3:
        label, code, hex_color = entry
        return label, code, hex_color
    label, code = entry
    _, hex_color = resolve_color_code(code)
    return label, code, hex_color


def srgb_to_lab(rgb: tuple[float, float, float]) -> tuple[float, float, float]:
    """Convert sRGB tuple in 0-1 range to CIE L*a*b* (D65)."""
    r, g, b = rgb

    def _pivot(value: float) -> float:
        if value <= 0.04045:
            return value / 12.92
        return ((value + 0.055) / 1.055) ** 2.4

    r_lin, g_lin, b_lin = (_pivot(v) for v in (r, g, b))

    # sRGB to XYZ (D65)
    x = r_lin * 0.4124564 + g_lin * 0.3575761 + b_lin * 0.1804375
    y = r_lin * 0.2126729 + g_lin * 0.7151522 + b_lin * 0.0721750
    z = r_lin * 0.0193339 + g_lin * 0.1191920 + b_lin * 0.9503041

    # Normalize by reference white
    x /= 0.95047
    y /= 1.0
    z /= 1.08883

    def _f(t: float) -> float:
        delta = 6 / 29
        if t > delta**3:
            return t ** (1 / 3)
        return t / (3 * delta * delta) + 4 / 29

    fx, fy, fz = (_f(v) for v in (x, y, z))
    l_val = 116 * fy - 16
    a_val = 500 * (fx - fy)
    b_val = 200 * (fy - fz)
    return l_val, a_val, b_val


def delta_e_cie76(lab1: tuple[float, float, float], lab2: tuple[float, float, float]) -> float:
    """Compute simple Euclidean delta E (CIE76) between two Lab triples."""
    return float(np.linalg.norm(np.subtract(lab1, lab2)))


def luminance(rgb: tuple[float, float, float]) -> float:
    """Return relative luminance for deciding contrasting text color."""
    r, g, b = rgb[:3]
    return 0.299 * r + 0.587 * g + 0.114 * b


def plot_palettes() -> plt.Figure:
    """Create a figure showing the generated candidate color pool."""
    count_needed = sum(
        1 for _, code in PATHWAY_COLOR_CHOICES + SUPERCLASS_COLOR_CHOICES if code == AUTO_CODE
    )
    colors = generate_candidate_colors(count_needed)
    fig, ax = plt.subplots(figsize=(max(12, 0.6 * len(colors)), 2.75))
    ax.set_xlim(0, len(colors))
    ax.set_ylim(0, 1)
    ax.axis("off")
    ax.set_title("Generated candidate colors", loc="left", fontsize=14, fontweight="bold")

    for idx, hex_color in enumerate(colors):
        rgb = mcolors.to_rgb(hex_color)
        ax.add_patch(plt.Rectangle((idx, 0), width=1, height=1, color=hex_color))
        text_color = "black" if luminance(rgb) > 0.55 else "white"
        ax.text(idx + 0.5, 0.55, hex_color, ha="center", va="center", fontsize=8, color=text_color)
        ax.text(idx + 0.5, -0.05, str(idx), ha="center", va="top", fontsize=9, color="black")

    fig.tight_layout()
    return fig


def resolve_color_code(code: str) -> tuple[tuple[float, float, float], str]:
    """Return (rgb tuple, hex string) for a short color code."""
    code = code.strip()
    if not code:
        raise ValueError("Empty color code provided")
    if code.startswith("#"):
        rgb = mcolors.to_rgb(code)
        return rgb, mcolors.to_hex(rgb)
    lower_code = code.lower()

    if lower_code.startswith("anchor-"):
        # anchor codes carry the hex color after the dash
        hex_color = lower_code.split("anchor-", 1)[1]
        if not hex_color.startswith("#"):
            hex_color = f"#{hex_color}"
    else:
        hex_color = None

    if hex_color is None:
        raise ValueError(f"Unknown color code '{code}' (expected hex or anchor-HEX)")
    rgb = mcolors.to_rgb(hex_color)
    return rgb, mcolors.to_hex(rgb)


@lru_cache(maxsize=None)
def _code_to_lab(code: str) -> tuple[tuple[float, float, float], tuple[float, float, float]]:
    rgb, _ = resolve_color_code(code)
    return rgb, srgb_to_lab(rgb)


def _is_locked(label: str, code: str) -> bool:
    """Return True if a color code should not be optimized."""
    if code.lower() in SPECIAL_CODES:
        return True
    return "donor" in label.lower()


def optimize_colors(
    entries: list[tuple[str, str]],
    *,
    min_delta_e: float = 24.0,
    min_delta_e_black: float | None = None,
    include_black_anchor: bool = True,
    seed: int = 1,
) -> list[tuple[str, str, str]]:
    """Greedy optimization to spread non-special colors apart using delta E."""
    rank_map: dict[str, int] = {}
    for idx, raw_label in enumerate(RANKED_LABELS):
        label, _ = _strip_pathway_suffix(raw_label)
        rank_map.setdefault(label.lower(), idx)

    def label_rank(label: str) -> int:
        return rank_map.get(label.lower(), len(rank_map) + 1000)

    anchor_labs = {
        keyword.lower(): srgb_to_lab(mcolors.to_rgb(hex_color))
        for keyword, hex_color in ANCHOR_KEYWORDS
    }
    anchor_hex = {keyword.lower(): mcolors.to_hex(hex_color) for keyword, hex_color in ANCHOR_KEYWORDS}

    def anchor_key_for_label(label: str) -> str | None:
        lower = label.lower()
        for keyword in anchor_labs:
            if keyword in lower:
                return keyword
        return None

    indexed_entries = list(enumerate(entries))
    locked: list[tuple[int, str, str, tuple[float, float, float]]] = []
    assignable: list[tuple[int, str]] = []
    for idx, (label, code) in indexed_entries:
        if _is_locked(label, code):
            _, lab = _code_to_lab(code)
            locked.append((idx, label, code, lab))
        else:
            assignable.append((idx, label))

    if min_delta_e_black is None:
        min_delta_e_black = min_delta_e
    generated = select_distinct_colors(
        len(assignable),
        min_delta_e=min_delta_e,
        min_delta_e_black=min_delta_e_black,
        seed=seed,
    )
    generated_labs = {hex_color: srgb_to_lab(mcolors.to_rgb(hex_color)) for hex_color in generated}

    group_entries: dict[str, list[tuple[int, str]]] = {}
    unanchored: list[tuple[int, str]] = []
    for idx, label in assignable:
        anchor_key = anchor_key_for_label(label)
        if anchor_key is None:
            unanchored.append((idx, label))
        else:
            group_entries.setdefault(anchor_key, []).append((idx, label))

    anchor_group_rank: dict[str, int] = {}
    for anchor_key, group in group_entries.items():
        anchor_group_rank[anchor_key] = min(label_rank(label) for _, label in group)

    ordered_anchor_groups = sorted(group_entries.keys(), key=lambda key: anchor_group_rank[key])

    def sort_by_rank(entry: tuple[int, str]) -> int:
        return label_rank(entry[1])

    remaining = list(generated)
    assigned: dict[int, tuple[str, str, str]] = {}

    for anchor_key in ordered_anchor_groups:
        anchor_lab = anchor_labs[anchor_key]
        for idx, label in sorted(group_entries[anchor_key], key=sort_by_rank):
            if not remaining:
                break
            best_hex = min(
                remaining,
                key=lambda hex_color: delta_e_cie76(generated_labs[hex_color], anchor_lab),
            )
            assigned[idx] = (label, f"anchor-{anchor_hex[anchor_key]}", best_hex)
            remaining.remove(best_hex)

    assigned_labs = [srgb_to_lab((0.0, 0.0, 0.0))] if include_black_anchor else []
    for _, _, hex_color in assigned.values():
        assigned_labs.append(srgb_to_lab(mcolors.to_rgb(hex_color)))

    def pick_farthest() -> str:
        def score(hex_color: str) -> float:
            lab = generated_labs[hex_color]
            if not assigned_labs:
                return float("inf")
            return min(delta_e_cie76(lab, other) for other in assigned_labs)

        return max(remaining, key=score)

    for idx, label in sorted(unanchored, key=sort_by_rank):
        if not remaining:
            break
        chosen_hex = pick_farthest()
        assigned[idx] = (label, chosen_hex, chosen_hex)
        assigned_labs.append(srgb_to_lab(mcolors.to_rgb(chosen_hex)))
        remaining.remove(chosen_hex)

    optimized = []
    for idx, (label, original_code) in indexed_entries:
        if idx in assigned:
            _, code, hex_color = assigned[idx]
            optimized.append((label, code, hex_color))
        else:
            if original_code == AUTO_CODE:
                raise ValueError(
                    "Auto color assignment failed; not enough generated colors "
                    "to satisfy constraints."
                )
            _, hex_color = resolve_color_code(original_code)
            optimized.append((label, original_code, hex_color))
    return optimized


def optimize_grouped(
    groups: list[tuple[str, list[tuple[str, str]]]],
    *,
    min_delta_e: float = 24.0,
    min_delta_e_black: float | None = None,
    seed: int = 1,
) -> list[tuple[str, list[tuple[str, str, str]]]]:
    """Optimize colors across all groups at once to avoid duplicate assignments."""
    flattened: list[tuple[int, str, int, str, str]] = []  # (global_idx, group_name, local_idx, label, code)
    counter = 0
    for group_name, entries in groups:
        for local_idx, (label, code) in enumerate(entries):
            flattened.append((counter, group_name, local_idx, label, code))
            counter += 1

    optimized_entries = optimize_colors(
        [(label, code) for _, _, _, label, code in flattened],
        min_delta_e=min_delta_e,
        min_delta_e_black=min_delta_e_black,
        seed=seed,
    )

    by_group: dict[str, list[tuple[int, tuple[str, str, str]]]] = {}
    for (global_idx, group_name, local_idx, _, _), (label, code, hex_color) in zip(flattened, optimized_entries, strict=True):
        by_group.setdefault(group_name, []).append((local_idx, (label, code, hex_color)))

    rebuilt: list[tuple[str, list[tuple[str, str, str]]]] = []
    for group_name, entries in groups:
        items = sorted(by_group.get(group_name, []), key=lambda x: x[0])
        rebuilt.append((group_name, [entry for _, entry in items]))

    return rebuilt


def build_color_choice_dict(
    pathways: list[tuple[str, str] | tuple[str, str, str]],
    superclasses: list[tuple[str, str] | tuple[str, str, str]],
) -> dict[str, dict[str, dict[str, str]]]:
    """Convert selections into a JSON-friendly nested dict."""
    def _build(entries: list[tuple[str, str] | tuple[str, str, str]]) -> dict[str, dict[str, str]]:
        mapping: dict[str, dict[str, str]] = {}
        for entry in entries:
            label, code, hex_color = normalize_entry(entry)
            mapping[label] = {"code": code, "hex": hex_color}
        return mapping

    return {
        "pathways": _build(pathways),
        "superclasses": _build(superclasses),
    }


def draw_color_rows(ax: plt.Axes, title: str, entries: list[tuple[str, str] | tuple[str, str, str]]) -> None:
    """Render labeled color swatches for a group of entries."""
    if not entries:
        ax.axis("off")
        return

    ax.set_xlim(0, 1)
    ax.set_ylim(0, len(entries))
    ax.axis("off")
    ax.set_title(title, loc="left", fontsize=13, fontweight="bold", pad=10)

    for idx, entry in enumerate(entries):
        label, code, hex_color = normalize_entry(entry)
        y = len(entries) - idx - 1
        ax.add_patch(plt.Rectangle((0.02, y + 0.1), width=0.18, height=0.8, color=hex_color, ec="black"))
        ax.text(
            0.24,
            y + 0.5,
            f"{label} ({code}, {hex_color})",
            va="center",
            ha="left",
            fontsize=10,
        )


def plot_color_assignments(groups: list[tuple[str, list[tuple[str, str] | tuple[str, str, str]]]]) -> plt.Figure:
    """Create a figure summarizing the chosen colors by category."""
    total_rows = sum(len(entries) for _, entries in groups)
    fig_height = max(3.5, 0.45 * total_rows)
    fig, axes = plt.subplots(len(groups), 1, figsize=(10, fig_height))

    axes = np.atleast_1d(axes).ravel().tolist()
    for ax, (title, entries) in zip(axes, groups, strict=True):
        draw_color_rows(ax, title, entries)

    fig.tight_layout()
    return fig


def write_json(mapping: dict[str, dict[str, dict[str, str]]], path: Path) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8") as fh:
        json.dump(mapping, fh, indent=2)
    print(f"Wrote color choices to {path}")


def _contains_auto(groups: list[tuple[str, list[tuple[str, str]]]]) -> bool:
    return any(code == AUTO_CODE for _, entries in groups for _, code in entries)


def nearest_pair(
    groups: list[tuple[str, list[tuple[str, str] | tuple[str, str, str]]]],
    *,
    include_black: bool = True,
) -> tuple[float, tuple[str, str], tuple[str, str]] | None:
    """Return closest pair among optimized (non-locked) entries; optional black anchor included."""
    all_entries: list[tuple[str, str, str]] = []
    for group_name, entries in groups:
        for entry in entries:
            label, code, hex_color = normalize_entry(entry)
            if _is_locked(label, code):
                continue
            all_entries.append((f"{group_name}: {label}", code, hex_color))

    if include_black:
        all_entries.append(("Anchor: black", "#000000", "#000000"))

    if len(all_entries) < 2:
        return None

    best: tuple[float, tuple[str, str], tuple[str, str]] | None = None
    labs: list[tuple[str, str, tuple[float, float, float]]] = []
    for label, code, hex_color in all_entries:
        lab = srgb_to_lab(mcolors.to_rgb(hex_color))
        labs.append((label, code, lab))

    for i in range(len(labs)):
        for j in range(i + 1, len(labs)):
            label_a, code_a, lab_a = labs[i]
            label_b, code_b, lab_b = labs[j]
            dist = delta_e_cie76(lab_a, lab_b)
            if best is None or dist < best[0]:
                best = (dist, (label_a, code_a), (label_b, code_b))
    return best


def main(
    palette_output: str | None = None,
    choices_output: str | None = None,
    json_output: str = "color_choices.json",
    *,
    optimize: bool = False,
    min_delta_e: float = 24.0,
    min_delta_e_black: float | None = None,
    seed: int = 1,
) -> None:
    groups = [("Pathways", PATHWAY_COLOR_CHOICES), ("Superclasses", SUPERCLASS_COLOR_CHOICES)]
    if optimize:
        groups = optimize_grouped(
            groups,
            min_delta_e=min_delta_e,
            min_delta_e_black=min_delta_e_black,
            seed=seed,
        )
    elif _contains_auto(groups):
        raise ValueError("Auto color codes require --optimize-colors to assign colors.")

    pathways, superclasses = groups[0][1], groups[1][1]
    palette_fig = plot_palettes()
    choices_fig = plot_color_assignments(groups)
    mapping = build_color_choice_dict(pathways, superclasses)
    write_json(mapping, Path(json_output).expanduser())
    nearest = nearest_pair(groups)
    if nearest:
        dist, (label_a, code_a), (label_b, code_b) = nearest
        print(f"Closest pair: {label_a} ({code_a}) vs {label_b} ({code_b}) with delta E {dist:.2f}")

    show_any = False
    if palette_output:
        out_path = Path(palette_output).expanduser()
        palette_fig.savefig(out_path, dpi=300, bbox_inches="tight")
        print(f"Saved palette figure to {out_path}")
    else:
        show_any = True

    if choices_output:
        out_path = Path(choices_output).expanduser()
        choices_fig.savefig(out_path, dpi=300, bbox_inches="tight")
        print(f"Saved selection figure to {out_path}")
    else:
        show_any = True

    if show_any:
        plt.show()
    else:
        plt.close(palette_fig)
        plt.close(choices_fig)


if __name__ == "__main__":
    import argparse

    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--palette-output",
        "-p",
        dest="palette_output",
        help="Optional path to save the raw palette swatch figure.",
    )
    parser.add_argument(
        "--choices-output",
        "-c",
        help="Optional path to save the figure that lists selected colors.",
    )
    parser.add_argument(
        "--choices-json",
        "-j",
        default=str(
            Path(__file__).resolve().parents[2]
            / "results"
            / "figures"
            / "palette"
            / "color_choices.candidate.json"
        ),
        help=(
            "File to write the selected color mapping as JSON. Defaults to a "
            "candidate path under results/; pass data/viz/color_choices.json to "
            "adopt a proposal and recolour every categorical figure."
        ),
    )
    parser.add_argument(
        "--optimize-colors",
        action="store_true",
        help="Spread non-special colors apart using a simple delta E heuristic (keeps c16/c18 and donor labels fixed).",
    )
    parser.add_argument(
        "--min-delta-e",
        type=float,
        default=24.0,
        help="Minimum desired delta E separation when optimizing colors (default: 24.0).",
    )
    parser.add_argument(
        "--min-delta-e-black",
        type=float,
        default=None,
        help="Minimum delta E separation from black when generating colors (defaults to --min-delta-e).",
    )
    parser.add_argument(
        "--seed",
        type=int,
        default=1,
        help="Random seed used for deterministic color generation (default: 1).",
    )
    args = parser.parse_args()
    main(
        palette_output=args.palette_output,
        choices_output=args.choices_output,
        json_output=args.choices_json,
        optimize=args.optimize_colors,
        min_delta_e=args.min_delta_e,
        min_delta_e_black=args.min_delta_e_black,
        seed=args.seed,
    )
