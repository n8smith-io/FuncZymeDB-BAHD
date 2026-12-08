#!/usr/bin/env python3
"""Render the matched database-only and assay-extended BAHD cladograms."""
from __future__ import annotations

import argparse
import csv
from collections import Counter
import json
from pathlib import Path

from Bio import Phylo
from matplotlib.collections import LineCollection
from matplotlib.patches import Wedge
import numpy as np

import manuscript_style as S
import matplotlib.pyplot as plt

TREE_DIR = S.ROOT / 'results/phylogeny/manuscript_trees'
ASSAY_TABLE = S.INPUTS / 'figure3/assay_annotations.tsv'
DATABASE = S.ROOT / 'data/database/BAHDv8.pfam.og.json'
REFERENCE_RADIUS_PT = 286
OUTER_RADIUS_PT = 270


def read_binary(path, tips=None):
    """Read an iTOL binary annotation table and its display fields."""
    with path.open(newline='') as handle:
        rows = list(csv.reader(handle))
    split = rows.index(['DATA'])
    options = {row[0]: row[1:] for row in rows[:split] if row}
    fields = options['FIELD_LABELS']
    colors = options['FIELD_COLORS']
    records = [row for row in rows[split + 1:] if row]
    values = {row[0]: [int(value) for value in row[1:]] for row in records}
    if (len(values) != len(records) or (tips is not None and set(values) != set(tips)) or
            len(fields) != len(colors) or len(set(fields)) != len(fields) or
            any(len(row) != len(fields) or set(row) - {-1, 0, 1} for row in values.values())):
        raise ValueError(f'Tree tips or ring columns do not match {path.name}')
    return fields, colors, values


def read_ranges(path, tree, tips):
    """Resolve iTOL range annotations to tree nodes and display colors."""
    with path.open(newline='') as handle:
        rows = list(csv.reader(handle, delimiter='\t'))
    for row in rows[rows.index(['DATA']) + 1:]:
        if not row:
            continue
        names = row[0].split('|')
        node = tips[names[0]] if len(names) == 1 else tree.common_ancestor(*(tips[n] for n in names))
        yield node, row[2], row[7]


def xy(radius, angle):
    """Convert polar tree coordinates to Cartesian coordinates."""
    return np.stack((radius * np.cos(angle), radius * np.sin(angle)), axis=-1)


def draw_tree(ax, tree, paths, assay_labels=None, acceptor_order=None,
              assay_orthogroups=None):
    """Render the rooted topology and aligned orthogroup and substrate annotation tracks."""
    terminals = tree.get_terminals()
    tips = {tip.name: tip for tip in terminals}
    if len(tips) != len(terminals):
        raise ValueError('Newick tip names must be unique')
    if len(terminals) < 2:
        raise ValueError('The radial tree requires at least two tips')
    donor_fields, donor_colors, donor_values = read_binary(paths['donor_type'], tips)
    acceptor_fields, acceptor_colors, acceptor_values = read_binary(paths['acceptor_categories'], tips)
    if acceptor_order:
        order = [acceptor_fields.index(field) for field in acceptor_order]
        order.extend(i for i in range(len(acceptor_fields)) if i not in order)
        acceptor_fields = [acceptor_fields[i] for i in order]
        acceptor_colors = [acceptor_colors[i] for i in order]
        acceptor_values = {tip: [row[i] for i in order] for tip, row in acceptor_values.items()}
    fields = [f'{name.title()} Donor' for name in donor_fields] + acceptor_fields
    colors = donor_colors + acceptor_colors
    values = np.array([donor_values[tip.name] + acceptor_values[tip.name] for tip in terminals])

    # Leave a 22-degree opening to the left of the top tip for the ring labels.
    theta = np.deg2rad(np.linspace(90, -248, len(terminals)))
    half_step = (theta[0] - theta[1]) / 2
    bounds = np.r_[theta + half_step, theta[-1] - half_step]
    start = bounds[0]
    indices = {tip: (i, i) for i, tip in enumerate(terminals)}
    angle = dict(zip(terminals, theta))
    height = dict.fromkeys(terminals, 0)
    for node in tree.get_nonterminals(order='postorder'):
        first, last = indices[node.clades[0]][0], indices[node.clades[-1]][1]
        indices[node] = (first, last)
        angle[node] = (angle[node.clades[0]] + angle[node.clades[-1]]) / 2
        height[node] = 1 + max(height[child] for child in node.clades)
    # iTOL's unscaled cladogram places every tip at the same radius and
    # spaces internal levels by their maximum remaining number of edges.
    root_radius = 10.36 / REFERENCE_RADIUS_PT
    # Leave room between tip endpoints and the donor rings for full sequence IDs.
    tip_radius = 110 / REFERENCE_RADIUS_PT
    radii = {node: tip_radius - (tip_radius - root_radius) * level / height[tree.root]
             for node, level in height.items()}

    og_radius = 161.24 / REFERENCE_RADIUS_PT
    og_ranges = list(read_ranges(paths['og_ranges'], tree, tips))
    if assay_orthogroups:
        # The prepared ranges use database tips only. Extend their white
        # singleton label backgrounds to assayed members of the same OGs.
        enzymes = json.loads(DATABASE.read_text())['enzymes']
        singleton_ogs = {
            enzymes[node.name]['orthology_data']['orthologous_group']
            for node, color, _ in og_ranges
            if node.is_terminal() and color == '#ffffff'
        }
        white_tips = {node.name for node, color, _ in og_ranges
                      if node.is_terminal() and color == '#ffffff'}
        og_ranges.extend((tips[name], '#ffffff', '')
                         for name, og in assay_orthogroups.items()
                         if og in singleton_ogs and name not in white_tips)
    og_ranges.sort(key=lambda row: -height[row[0]])
    for node, color, _ in og_ranges:
        first, last = indices[node]
        inner = radii[node]
        if color.startswith('rgb('):
            color = tuple(int(part) / 255 for part in color[4:-1].split(','))
        ax.add_patch(Wedge((0, 0), og_radius, np.rad2deg(bounds[last + 1]), np.rad2deg(bounds[first]),
                           width=og_radius - inner, facecolor=color, edgecolor='none', zorder=0))

    arcs = []
    branches = []
    for parent in tree.get_nonterminals():
        angles = [angle[child] for child in parent.clades]
        arcs.append(xy(radii[parent], np.linspace(min(angles), max(angles), 45)))
        branches.extend(xy(np.array([radii[parent], radii[child]]), angle[child])
                        for child in parent.clades)
    ax.add_collection(LineCollection(arcs + branches, colors='black', linewidths=.195, zorder=2))
    supported = [node for node in tree.get_nonterminals() if (node.confidence or 0) >= 90]
    if supported:
        points = np.array([xy(radii[node], angle[node]) for node in supported])
        ax.scatter(*points.T, s=2.39**2, c='black', linewidths=0, zorder=3)

    assay_labels = assay_labels or {}
    if assay_labels.keys() - tips.keys():
        raise ValueError('Assay labels must match tips in the supplemented tree')
    for tip, t in zip(terminals, theta):
        degrees = np.rad2deg(t)
        flip = np.cos(t) < 0
        label = assay_labels.get(tip.name, tip.name.replace('_', ' '))
        ax.text(*xy(tip_radius + .0023, t), label, rotation=degrees + 180 * flip,
                rotation_mode='anchor', ha='right' if flip else 'left', va='center',
                fontsize=2.65, fontweight='bold' if tip.name in assay_labels else 'normal',
                gid='embedded-tip-' + tip.name)

    # The donor and acceptor grids occupy separate bands in the iTOL export.
    donor_rings = np.linspace(162.70, 166.69, len(donor_fields)) / REFERENCE_RADIUS_PT
    acceptor_rings = np.linspace(172.22, 281.78, len(acceptor_fields)) / REFERENCE_RADIUS_PT
    rings = np.r_[donor_rings, acceptor_rings]
    grid = [xy(radius, np.linspace(theta[0], theta[-1], 600)) for radius in rings]
    for band in (donor_rings, acceptor_rings):
        grid.extend(xy(band[[0, -1]], t) for t in theta)
    ax.add_collection(LineCollection(grid, colors='#aeaeae', linewidths=.097, zorder=1))
    for j, (field, color, radius) in enumerate(zip(fields, colors, rings)):
        diameter = 3.98 if j < len(donor_fields) else 4.215
        for value in (0, 1):
            selected = theta[values[:, j] == value]
            if selected.size:
                linewidth = .65 if field == 'Aromatic Donor' and value == 0 else .097
                # Thicken the ring inward to preserve its outer diameter in the donor band.
                marker_diameter = diameter + .097 - linewidth
                ax.scatter(*xy(radius, selected).T, s=marker_diameter**2,
                           c=color if value == 1 else 'white', edgecolors=color,
                           linewidths=linewidth, zorder=3)
        label = f'{field}-type' if j < len(donor_fields) else field
        ax.text(*xy(radius, start + np.deg2rad(1)), label, ha='right', va='center', fontsize=3.43,
                gid=f'embedded-ring-{j}')

    clade_ranges = sorted(read_ranges(paths['clade_only_labels'], tree, tips),
                          key=lambda row: indices[row[0]])
    for node, _, label in clade_ranges:
        first, last = indices[node]
        left, right = bounds[first], bounds[last + 1]
        middle = (left + right) / 2
        ax.add_patch(Wedge((0, 0), 1, np.rad2deg(right), np.rad2deg(left),
                           width=1 - radii[node], facecolor='none', edgecolor='black',
                           linewidth=.097, zorder=1))
        ax.text(*xy(1.02, middle), label.replace('C:', 'Clade '), rotation=np.rad2deg(middle) - 90,
                ha='center', va='center')
    ax.set(xlim=(-1.045, 1.045), ylim=(-1.045, 1.045), aspect='equal')
    ax.axis('off')

    return terminals, fields, values, og_ranges, clade_ranges, supported


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--itol-prefix', type=Path,
                        help='Common prefix of the rooted Newick and iTOL annotation files')
    parser.add_argument('--tree-dir', type=Path, default=TREE_DIR,
                        help='Directory containing the prepared database and assay trees')
    parser.add_argument('--assayed', action='store_true', help='Draw the supplementary assay tree')
    parser.add_argument('--output', type=Path)
    parser.add_argument('--font-dir', type=Path)
    parser.add_argument('--dpi', type=int, default=300)
    args = parser.parse_args()
    variant = 'assayed' if args.assayed else 'database'
    figure_number = 11 if args.assayed else 3
    prefix_name = 'supplementary_figure' if args.assayed else 'figure'
    filename = f'{prefix_name}{figure_number}.pdf'
    output = (args.output or S.OUT / filename).resolve()
    prefix = (args.itol_prefix or args.tree_dir / variant / 'figure3').resolve()
    tree_path = prefix.with_name(prefix.name + '.itol.tree')
    paths = {name: prefix.with_name(f'{prefix.name}_{name}.itol.txt') for name in
             ('donor_type', 'acceptor_categories', 'og_ranges', 'clade_only_labels')}
    if not tree_path.is_file() and args.itol_prefix is None:
        parser.error(f'Missing {tree_path}. Run code/phylo/prepare_manuscript_trees.py after inference.')
    sources = [tree_path, *paths.values(), Path(__file__), Path(S.__file__)]
    tree_provenance = prefix.with_suffix('.provenance.json')
    inference = {}
    if tree_provenance.is_file():
        inference = json.loads(tree_provenance.read_text())
        sources.append(tree_provenance)
    assay_labels = {}
    assay_orthogroups = {}
    acceptor_order = None
    if args.assayed:
        with ASSAY_TABLE.open(newline='') as handle:
            assays = list(csv.DictReader(handle, delimiter='\t'))
        assay_labels = {row['id_in_tree']: row['plot_label'] for row in assays}
        assay_orthogroups = {row['id_in_tree']: row['orthogroup'] for row in assays}
        sources.extend([ASSAY_TABLE, DATABASE])
        if args.itol_prefix is None:
            acceptor_reference = args.tree_dir / 'database/figure3_acceptor_categories.itol.txt'
            acceptor_order, _, _ = read_binary(acceptor_reference)
            sources.append(acceptor_reference)
    fonts = S.configure(args.font_dir)
    tree = Phylo.read(tree_path, 'newick')
    fig = plt.figure(figsize=S.PAGE)
    # Center both trees at the same position on the US Letter page.
    extent = 1.045 * OUTER_RADIUS_PT
    ax = fig.add_axes([(308 - extent) / 612, (792 - 322.25 - extent) / 792,
                       2 * extent / 612, 2 * extent / 792])
    tips, fields, values, og_ranges, clade_ranges, supported = draw_tree(
        ax, tree, paths, assay_labels, acceptor_order, assay_orthogroups)
    if args.assayed:
        title = 'BAHD phylogeny with assayed enzymes'
        intro = (f'The maximum-likelihood tree includes {len(tips) - len(assay_labels)} database BAHDs '
                 'and the ten enzymes assayed in Figures 4 and 7. Bold labels mark SlSpmHT and ZmPHT from '
                 'Figure 4 and G1–G8 from Figure 7. Parentheses give sequence IDs for entries without '
                 'a supported activity.')
    elif inference:
        title = 'BAHD phylogeny and substrate annotations'
        intro = f'The maximum-likelihood tree includes {len(tips)} Pfam-verified database BAHDs.'
    else:
        title = 'BAHD phylogeny and substrate annotations'
        intro = 'The radial tree shows the rooted IQ-TREE consensus.'
    singleton_caption = ('mark orthogroups represented by a single database enzyme in Figure 3, '
                         'including any newly assayed members.' if args.assayed else
                         'mark single-tip orthogroups.')
    body = (f'{intro} The tree is rooted on the Chara braunii HQT-like sequence. The drawing does not show '
            'inferred branch lengths. Black circles mark support of at least 90% across 1,000 ultrafast '
            'bootstrap replicates. Colored sectors show database orthogroups and white label backgrounds '
            f'{singleton_caption} Inner rings indicate donor types and outer rings indicate NPClassifier acceptor categories.')
    caption = S.caption(fig, figure_number, title, body, top=1.95,
                        prefix='Supplementary Figure' if args.assayed else 'Figure')
    metadata = dict(figure=figure_number, supplementary=args.assayed, font_files=fonts,
                    n_tips=len(tips), n_supported_nodes=len(supported),
                    branch_length_scaling=False, bootstrap_minimum=90,
                    model=inference.get('model'), tree_type=inference.get('tree_type'), seed=inference.get('seed'),
                    assayed_tips=assay_labels,
                    n_og_ranges=len(og_ranges), clades=[label for _, _, label in clade_ranges],
                    rings={field: dict(Counter(map(str, values[:, i]))) for i, field in enumerate(fields)})
    if args.assayed:
        metadata['white_background_tips'] = sorted(node.name for node, color, _ in og_ranges
                                                   if node.is_terminal() and color == '#ffffff')
    S.save(fig, output, metadata, caption, sources=sources, dpi=args.dpi)
    with output.with_name(output.stem + '_tip_annotations.tsv').open('w', newline='') as handle:
        writer = csv.writer(handle, delimiter='\t')
        if args.assayed:
            writer.writerow(['tip', 'assay_label', *fields])
            writer.writerows([tip.name, assay_labels.get(tip.name, ''), *row]
                             for tip, row in zip(tips, values))
        else:
            writer.writerow(['tip', *fields])
            writer.writerows([tip.name, *row] for tip, row in zip(tips, values))


if __name__ == '__main__':
    main()
