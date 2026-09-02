#!/usr/bin/env python3
"""Draft subtle OG-transfer callouts on the published circular tree page.

The source preprint is never modified.  Page 28 is first extracted as a
standalone vector PDF, converted to SVG, and given two dashed-grey ellipses
around compact annotation-dot motifs that correspond to unrestricted-only
best-hit recoveries in ``og_transfer_true_positive_overlap_associations.tsv``:

* the adjacent Cbra HQT-like / Sgla RAS rows at the top; and
* the Sspl 5MAT2 / Vvin 3AT rows on the left.

The ellipses are deliberately unlabeled in the artwork.  Their interpretation
belongs in the caption, and omitting callout text keeps this draft compatible
with later multi-panel assembly.
"""

from __future__ import annotations

import argparse
import shutil
import subprocess
from dataclasses import dataclass
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parents[2]
DEFAULT_SOURCE = REPO_ROOT / "scratch/2026.06.09.730906v1.full.pdf"
DEFAULT_OUTPUT_DIR = REPO_ROOT / "scratch/og_transfer_tree_overlay_2026-08-12"


@dataclass(frozen=True)
class Ellipse:
    key: str
    cx: float
    cy: float
    rx: float
    ry: float
    rotation: float = 0.0


# Coordinates are PDF points on the extracted 612 x 792 pt page.  They were
# registered against the vector leaf labels and checked on a 400-dpi render.
ELLIPSES = (
    Ellipse("cbra_hqt_like__sgla_ras", 313.5, 111.0, 9.0, 27.0, 0.0),
    Ellipse("sspl_5mat2__vvin_3at", 113.0, 341.5, 27.0, 11.0, -13.0),
)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--source", type=Path, default=DEFAULT_SOURCE)
    parser.add_argument("--page", type=int, default=28)
    parser.add_argument("--output-dir", type=Path, default=DEFAULT_OUTPUT_DIR)
    parser.add_argument("--dpi", type=int, default=400)
    return parser.parse_args()


def require_program(name: str) -> str:
    resolved = shutil.which(name)
    if not resolved:
        raise RuntimeError(f"Required program is not on PATH: {name}")
    return resolved


def run_command(arguments: list[str]) -> None:
    subprocess.run(arguments, check=True)


def overlay_markup() -> str:
    ellipses = []
    for item in ELLIPSES:
        transform = (
            f' transform="rotate({item.rotation:g} {item.cx:g} {item.cy:g})"'
            if item.rotation
            else ""
        )
        ellipses.append(
            f'  <ellipse id="{item.key}" cx="{item.cx:g}" cy="{item.cy:g}" '
            f'rx="{item.rx:g}" ry="{item.ry:g}"{transform} fill="none" '
            'stroke="#777777" stroke-width="1.15" stroke-dasharray="3.2 2.4" '
            'stroke-linecap="round" vector-effect="non-scaling-stroke" />'
        )
    return (
        '<g id="og-transfer-callouts" aria-label="OG transfer examples">\n'
        + "\n".join(ellipses)
        + "\n</g>\n"
    )


def add_overlay(source_svg: Path, destination_svg: Path) -> None:
    text = source_svg.read_text(encoding="utf-8")
    closing = text.rfind("</svg>")
    if closing < 0:
        raise ValueError(f"No closing SVG tag in {source_svg}")
    destination_svg.write_text(
        text[:closing] + overlay_markup() + text[closing:], encoding="utf-8"
    )


def main() -> int:
    args = parse_args()
    if args.page < 1:
        raise ValueError("--page is one-indexed and must be positive")
    if not args.source.is_file():
        raise FileNotFoundError(args.source)

    pdfseparate = require_program("pdfseparate")
    pdftocairo = require_program("pdftocairo")
    rsvg_convert = require_program("rsvg-convert")
    args.output_dir.mkdir(parents=True, exist_ok=True)

    sliced_pdf = args.output_dir / f"tree_page_{args.page}_source.pdf"
    base_svg = args.output_dir / f"tree_page_{args.page}_source.svg"
    annotated_svg = args.output_dir / f"tree_page_{args.page}_og_transfer_draft.svg"
    annotated_pdf = args.output_dir / f"tree_page_{args.page}_og_transfer_draft.pdf"
    preview_stem = args.output_dir / f"tree_page_{args.page}_og_transfer_draft"

    run_command(
        [
            pdfseparate,
            "-f",
            str(args.page),
            "-l",
            str(args.page),
            str(args.source),
            str(sliced_pdf),
        ]
    )
    run_command([pdftocairo, "-svg", str(sliced_pdf), str(base_svg)])
    add_overlay(base_svg, annotated_svg)
    run_command(
        [
            rsvg_convert,
            "-d",
            "72",
            "-p",
            "72",
            "-f",
            "pdf",
            "-o",
            str(annotated_pdf),
            str(annotated_svg),
        ]
    )
    run_command(
        [
            pdftocairo,
            "-png",
            "-singlefile",
            "-r",
            str(args.dpi),
            str(annotated_pdf),
            str(preview_stem),
        ]
    )

    print(f"source page: {sliced_pdf}")
    print(f"annotated SVG: {annotated_svg}")
    print(f"annotated PDF: {annotated_pdf}")
    print(f"preview: {preview_stem.with_suffix('.png')}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
