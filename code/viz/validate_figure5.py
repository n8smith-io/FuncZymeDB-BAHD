#!/usr/bin/env python3
"""Validate Figures 5, 6 and S7 and refresh the main figure build manifest."""
import argparse
from collections import Counter
import hashlib
import json
from pathlib import Path
import re
import subprocess
import xml.etree.ElementTree as ET

from manuscript_style import paired_ci_label

ROOT = Path(__file__).resolve().parents[2]
OUT = ROOT / 'results/manuscript_figures'


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--figure-dir", type=Path, default=OUT)
    parser.add_argument("--endpoint-stats", type=Path,
                        default=ROOT / 'data/ml/eval/figure5_current_endpoints/statistics.json')
    args = parser.parse_args()
    out = args.figure_dir
    metadata = json.loads((out / 'figure5.json').read_text())
    stats = json.loads(args.endpoint_stats.read_text())
    if max(v['max_absolute_error'] for v in stats['validation']) > 1e-12:
        raise ValueError('Canonical metric checks failed')
    panel_d = metadata['D']
    if (panel_d['x_limits'] != [80, 0] or panel_d['bin_width'] != 5
            or panel_d['line_bin_width'] != 2.5 or panel_d['tick_spacing'] != 10
            or panel_d['tick_label_spacing'] != 20):
        raise ValueError('Incorrect Euclidean histogram settings')
    supplement = json.loads((out / 'supplementary_figure7.json').read_text())
    guarded, unguarded = 'LOUGO@70', 'LOOCV (no homology guard)'
    evaluation = json.loads((out / 'figure6.json').read_text())
    panels = {'A': ('donor', 'macro_aupr', guarded),
              'B': ('superclass', 'macro_aupr', guarded),
              'C': ('superclass', 'micro_aupr', guarded),
              'D': ('donor', 'macro_aupr', unguarded),
              'E': ('superclass', 'macro_aupr', unguarded),
              'F': ('superclass', 'micro_aupr', unguarded)}
    if supplement['heatmap']['evaluation'] != guarded or evaluation['H']['evaluation'] != 'LOOCV':
        raise ValueError('Incorrect heatmap evaluation')
    for heatmap, regime in ((supplement['heatmap'], guarded), (evaluation['H'], unguarded)):
        source, = [row['source'] for row in stats['validation']
                   if (row['endpoint'], row['metric'], row['evaluation'], row['model'])
                   == ('superclass', 'macro_aupr', regime, 'lr')]
        if (heatmap['benchmark_reference'] != stats['reference']
                or heatmap['source'] != source
                or heatmap['source_sha256'] != stats['source_sha256'][source]
                or {'superclass::' + label for label in heatmap['rows']}
                != set(stats['endpoints']['superclass']['node_names'])):
            raise ValueError(f'{regime} heatmap does not match the current benchmark')
    for key in ('rows', 'positive_enzymes_per_row'):
        if evaluation['H'][key] != supplement['heatmap'][key]:
            raise ValueError('Figure 6 and Supplementary Figure 7 heatmap labels differ')
    fonts = {5: validate_panels('figure5', metadata, {}, 'ABCDE', out),
             6: validate_panels('figure6', evaluation, panels, 'ABCDEFGH', out)}
    validate_panels('supplementary_figure7', supplement, {}, '', out)
    build_path = out / 'build_manifest.json'
    build = json.loads(build_path.read_text()) if build_path.exists() else {'figures': []}
    entries = [e for e in build['figures'] if e['figure'] not in fonts]
    for number, embedded_fonts in fonts.items():
        files = [out / f'figure{number}{suffix}' for suffix in ('.pdf', '.svg', '.png', '.json', '.caption.txt')]
        entries.append(dict(figure=number, embedded_pdf_fonts=embedded_fonts, page_points=[612, 792],
                            artifacts_sha256={p.name: hashlib.sha256(p.read_bytes()).hexdigest() for p in files}))
    build['figures'] = sorted(entries, key=lambda e: e['figure'])
    verified_figures = ', '.join(str(entry['figure']) for entry in build['figures'])
    build['scope'] = f'Validated current builds for Figures {verified_figures}.'
    if 'pending' in build:
        build['pending'] = [e for e in build['pending'] if e['figure'] not in fonts]
    build_path.write_text(json.dumps(build, indent=2) + '\n')
    n_contrasts = 4 * len(panels)
    print(f'Verified Figures 5, 6 and S7 panel mappings, {n_contrasts} paired contrasts, '
          'unclipped CIs, and PDF/SVG exports.')


def validate_panels(stem, metadata, panels, letters, out=OUT):
    baselines = {'sequence', 'structure', 'cosine', 'euclidean'}
    svg = ET.parse(out / f'{stem}.svg').getroot()
    counts = Counter(e.get('id') for e in svg.iter() if e.get('id'))
    if any(n > 1 for n in counts.values()):
        raise ValueError(f'{stem}: duplicate SVG IDs')
    if {key for key in counts if key.startswith('panel-')} != {f'panel-{letter}' for letter in letters}:
        raise ValueError(f'{stem}: incorrect panel letters')
    for letter in letters:
        label = svg.find(f".//*[@id='panel-{letter}']/{{*}}text")
        if (label is None or label.text != letter or 'font-style: italic' not in label.get('style', '')
                or 'font-weight: 700' not in label.get('style', '')):
            raise ValueError(f'{stem}: panel {letter} must use uppercase bold italic text')
    for panel, (endpoint, metric, regime) in panels.items():
        block = metadata[panel]
        rows, contrasts = block['values'], block['paired']
        if (len(rows) != 5 or {r['model'] for r in rows} != {'lr', *baselines}
                or len(contrasts) != 4
                or {(r['model_a'], r['model_b']) for r in contrasts}
                != {('lr', model) for model in baselines}):
            raise ValueError(f'{panel}: missing methods or paired contrasts')
        if any((r['endpoint'], r['metric'], r['evaluation']) != (endpoint, metric, regime)
               for r in rows + contrasts):
            raise ValueError(f'{panel}: wrong estimand or regime')
        for row in rows:
            if row['n_seeds'] != 1:
                raise ValueError(f'{panel}: wrong seed count')
            low, high = block['x_limits']
            if row['lower'] < low - 1e-12 or row['upper'] > high + 1e-12:
                raise ValueError(f'{panel}: a displayed confidence interval is clipped')
        for index, row in enumerate(contrasts):
            excludes_zero = row['lower'] > 0 or row['upper'] < 0
            gid = f'{panel}-paired-{index}'
            if row['ci_excludes_zero'] != excludes_zero or (gid in counts) != excludes_zero or (f'{gid}-label' in counts) != excludes_zero:
                raise ValueError(f'{panel}: incorrect paired bracket')
            if excludes_zero:
                label = svg.find(f".//*[@id='{gid}-label']/{{*}}text")
                if label is None or label.text != paired_ci_label(row['lower'], row['upper']):
                    raise ValueError(f'{panel}: incorrect paired interval bounds for {gid}')
    pdf = str(out / f'{stem}.pdf')
    font_report = subprocess.check_output(['pdffonts', pdf], text=True)
    fonts = [line.split()[0] for line in font_report.splitlines()[2:] if line.strip()]
    if not fonts or any('Arial' not in font for font in fonts):
        raise ValueError(f'{stem}: PDF font substitution')
    info = subprocess.check_output(['pdfinfo', pdf], text=True)
    if not re.search(r'Pages:\s+1\b', info) or not re.search(r'Page size:\s+612 x 792 pts', info):
        raise ValueError(f'{stem}: PDF is not a single Letter page')
    return fonts


if __name__ == '__main__':
    main()
