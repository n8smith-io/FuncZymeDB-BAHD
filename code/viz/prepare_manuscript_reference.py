#!/usr/bin/env python3
"""Freeze original manuscript vector measurements and artwork for Figures 1, 2, 4.

conda run -n fz python code/viz/prepare_manuscript_reference.py

Run only to intentionally replace the reference snapshot. Normal figure builds
read the curated JSON/PNG inputs, not the original PDF or a mutable database.
All paths remain vectors; only the original heatmap and spectrum insets are
raster images. No scientific values are inferred from raster colors.
"""
from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path

# Load Matplotlib's C++ runtime before MuPDF on the cluster's older system ABI.
import matplotlib.pyplot as plt
import fitz

from manuscript_style import ROOT, INPUTS


def geometry(value):
    if isinstance(value, (fitz.Point, fitz.Rect, fitz.Quad)):
        return [geometry(x) for x in value]
    if isinstance(value, (tuple, list)):
        return [geometry(x) for x in value]
    return value


def freeze(page, source, number):
    drawings = []
    for d in page.get_drawings():
        drawings.append({k: geometry(d[k]) for k in (
            "items", "rect", "type", "color", "fill", "width", "closePath",
            "dashes", "fill_opacity", "stroke_opacity", "even_odd", "seqno")})
    text, images = [], []
    for block in page.get_text("dict")["blocks"]:
        if block["type"] == 1:
            filename = f"figure{number}_image{len(images)}.{block['ext']}"
            (INPUTS / filename).write_bytes(block["image"])
            images.append({"file": filename, "bbox": block["bbox"]})
            continue
        for line in block.get("lines", []):
            for span in line["spans"]:
                text.append({k: span[k] for k in ("text", "origin", "bbox", "size", "font", "flags", "color")}
                            | {"direction": line["dir"]})
    # Keep captions as semantic prose, without the PDF's line breaks.
    cutoff = {1: 650, 2: 640, 4: 600}[number]
    caption_lines = []
    for block in page.get_text("dict")["blocks"]:
        for line in block.get("lines", []):
            if line["bbox"][1] > cutoff:
                caption_lines.append("".join(s["text"] for s in line["spans"]))
    caption = " ".join(caption_lines)
    return {"figure": number, "source_pdf": str(source.relative_to(ROOT)),
            "source_pdf_sha256": hashlib.sha256(source.read_bytes()).hexdigest(),
            "page": page.number + 1, "page_points": [612, 792],
            "provenance": "Original published plot primitives; frozen values, not current-database recomputation.",
            "drawings": drawings, "text": text, "images": images, "original_caption": caption}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--pdf", type=Path, default=ROOT / "scratch/2026.06.09.730906v1.full.pdf")
    args = parser.parse_args()
    INPUTS.mkdir(parents=True, exist_ok=True)
    with fitz.open(args.pdf) as doc:
        for number, page in ((1, 25), (2, 26), (4, 28)):
            snapshot = freeze(doc[page], args.pdf, number)
            path = INPUTS / f"figure{number}_reference.json"
            path.write_text(json.dumps(snapshot, indent=2) + "\n")
            print(path.relative_to(ROOT))


if __name__ == "__main__":
    main()
