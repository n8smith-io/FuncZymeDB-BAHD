#!/usr/bin/env python3
"""Regenerate manuscript Figures 1–7 with one command.

conda run -n fz python code/viz/generate_manuscript_figures.py
conda run -n fz python code/viz/generate_manuscript_figures.py --figures 1 2 3 4

Uses database calculations for 1/2/4, rooted tree annotations for 3, and
persisted numerical model inputs for 5/6/7. Supplied assay artwork is incorporated
into Figures 4 and 7.
"""
from __future__ import annotations

import argparse
from collections import Counter
import hashlib
import json
from pathlib import Path
import re
import subprocess
import sys
import xml.etree.ElementTree as ET

ROOT = Path(__file__).resolve().parents[2]
NUMBERS = (1, 2, 3, 4, 5, 6, 7)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--figures", nargs="+", type=int, choices=NUMBERS, default=NUMBERS)
    parser.add_argument("--font-dir", type=Path, help="Directory containing Arial TTF files.")
    args = parser.parse_args()
    out = ROOT / "results/manuscript_figures"
    out.mkdir(parents=True, exist_ok=True)
    entries = []
    for number in dict.fromkeys(args.figures):
        command = [sys.executable, str(ROOT / f"code/viz/plot_main_figure{number}.py")]
        if args.font_dir:
            command += ["--font-dir", str(args.font_dir.resolve())]
        print(f"Generating Figure {number}...", flush=True)
        log = out / f"figure{number}.build.log"
        with log.open("w") as handle:
            result = subprocess.run(command, cwd=ROOT, stdout=handle, stderr=subprocess.STDOUT)
        if result.returncode:
            print(log.read_text()[-12000:], file=sys.stderr)
            raise SystemExit(f"Figure {number} failed; see {log}")
        paths = [out / f"figure{number}{suffix}" for suffix in (".pdf", ".svg", ".png", ".json", ".caption.txt")]
        for path in paths:
            if not path.exists():
                raise RuntimeError(f"Missing expected artifact: {path}")
        svg = ET.parse(paths[1]).getroot()
        ids = Counter(e.get("id") for e in svg.iter() if e.get("id"))
        if any(count > 1 for count in ids.values()):
            raise RuntimeError(f"Figure {number} has duplicate SVG IDs")
        font_report = subprocess.check_output(["pdffonts", str(paths[0])], text=True)
        fonts = [line.split()[0] for line in font_report.splitlines()[2:] if line.strip()]
        if not fonts or any("Arial" not in name for name in fonts):
            raise RuntimeError(f"Figure {number} contains substituted PDF fonts: {fonts}")
        page_report = subprocess.check_output(["pdfinfo", str(paths[0])], text=True)
        if not re.search(r"Pages:\s+1\b", page_report) or not re.search(r"Page size:\s+612 x 792 pts", page_report):
            raise RuntimeError(f"Figure {number} is not a single US Letter page")
        entries.append({"figure": number,
                        "embedded_pdf_fonts": fonts, "page_points": [612, 792],
                        "artifacts_sha256": {p.name: hashlib.sha256(p.read_bytes()).hexdigest() for p in paths}})
        print(f"  results/manuscript_figures/figure{number}.pdf", flush=True)
    manifest = {"figures": entries, "font_family": "Arial", "external_font_size_pt": 8,
                "panel_letter_size_pt": 16,
                "internal_text_exceptions": "Network and tree labels, OG count and lineage callouts, numbered prediction markers, mathematical superscripts, and text in supplied assay artwork.",
                "scope": "The figures selected in this invocation."}
    (out / "build_manifest.json").write_text(json.dumps(manifest, indent=2) + "\n")


if __name__ == "__main__":
    main()
