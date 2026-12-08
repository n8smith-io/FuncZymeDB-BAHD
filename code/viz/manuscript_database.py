"""Manuscript database panels, calculated with the original analysis functions.

Counts and computational layouts are rebuilt from source data.
Figure 4 incorporates supplied assay artwork.
"""
from __future__ import annotations
import argparse
from collections import Counter, defaultdict
import hashlib
from itertools import combinations
import json
from pathlib import Path
import sys

import manuscript_style as S
import palette as P
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D
from matplotlib.patches import Ellipse, Patch
from matplotlib.path import Path as PlotPath
from matplotlib.colors import LogNorm, Normalize
from matplotlib.ticker import NullLocator, PercentFormatter
from matplotlib.transforms import Bbox, offset_copy
import networkx as nx
import numpy as np
import pandas as pd
from scipy.optimize import differential_evolution

ROOT = S.ROOT
MANUSCRIPT_DB = ROOT / 'data/database/BAHDv8.pfam.og.json'
FIGURE2_LAYOUT_SEED = 0
FIGURE2_ELLIPSE_OVERLAP = S.INPUTS / 'figure2_original_ellipse_overlap.tsv'
# Figure 4A callouts in segment order. X is on the original 203-count scale;
# Y is relative to the bar center, in units of the spacing between rows.
FIGURE4_CALLOUTS = {
    'binomial_name': ((3, -.47), (2, .48), (53, .70), (59, .38), (93, -.47)),
    'genus': ((4, .47), (43, .47)),
    'family': ((65, .70), (112, .89), (112, .52)),
    'order': ((11, -.53), (23, .43)),
    'clade1': ((7, .47), (40, .47)),
    'clade2': ((6, .47), (41, .47)),
    'clade3': ((21, .47), (52, .47)),
    'clade4': ((11, .44), (67, .42)),
    'clade5': ((27, .47),),
    'clade6': ((10, .42),),
    'clade7': ((9, .42),),
}
FIGURE4_TIED_LINEAGE_ORDER = {
    'binomial_name': ('Pinus taeda', 'Eragrostis curvula', 'Sequoiadendron giganteum'),
    'family': ('Pinaceae', 'Solanaceae'),
}
# Figure 4B count offsets in points from each node to the right-aligned baseline.
FIGURE4_TAXON_COUNT_OFFSETS = {
    'clade8': (-1.45, -7.39),
    'clade7': (-1.98, -6.76),
    'clade6': (-1.67, -7.48),
    'clade5': (-1.45, -7.39),
    'clade4': (-2.00, -6.84),
    'clade3': (-1.92, -7.39),
    'clade2': (-2.10, -7.08),
    'clade1': (-1.58, -7.54),
    'order': (-2.28, -8.94),
    'family': (-2.18, -7.69),
    'genus': (-1.45, -6.48),
    'binomial_name': (.87, -7.39),
}
sys.path[:0] = [str(ROOT/'code/database'), str(ROOT/'code/orthology')]
import summarize_enz_db as summary
import phytozome_species_seq_coverage as coverage
import substrate_classes_by_seq as compounds
import acceptor_superclass_donor_network as network
import og_narrowest_lineage_counts as orthology


def axes(fig, x, y, w, h):
    """Position an axis using inches on the US Letter manuscript page."""
    return fig.add_axes([x/8.5, y/11, w/8.5, h/11])


def letter(fig, name, x, y):
    """Place a panel identifier with a stable SVG ID."""
    fig.text(x/8.5, y/11, name, fontsize=16, fontweight='bold',
             fontstyle='italic', gid='panel-'+name)


def table(output, suffix, rows):
    """Write a panel's source table adjacent to its figure output."""
    frame = rows if isinstance(rows, pd.DataFrame) else pd.DataFrame(rows)
    frame.to_csv(output.with_name(output.stem+suffix+'.tsv'), sep='\t', index=False)
    return frame


def sequence_bars(db, lineage, genome_list):
    """Compute sequence-status counts by species and prepare the plotted groups."""
    refs, _ = summary._parse_phytozome_species_list(genome_list)
    groups = defaultdict(Counter)
    evidence = []
    for key, entry in db['enzymes'].items():
        species = summary._clean_valid_string(entry.get('organism'))
        if not species:
            raise ValueError(f'Missing organism: {key}')
        fasta = summary._clean_valid_string(entry.get('fasta_id'))
        category = ('no_seq' if not fasta else 'unique' if fasta ==
                    summary._clean_valid_string(entry.get('enzyme_id') or key) else 'redundant')
        # Keep the literature spelling in the evidence table and pool the moss synonyms for counts.
        counted_species = 'Physcomitrium patens' if species == 'Physcomitrella patens' else species
        groups[counted_species][category] += 1
        evidence.append(dict(enzyme_id=key, species=species, fasta_id=fasta,
                             sequence_status=category))
    species_rows = [coverage.SpeciesCounts(name=name, total=sum(c.values()),
        unique=c['unique'], redundant=c['redundant'], no_seq=c['no_seq'],
        phytozome_selected=False, phytozome14=summary._normalize_species_key(name) in refs,
        normalized_name=coverage._normalize_species_name(name)) for name,c in groups.items()]
    species_rows.sort(key=lambda r: (-r.total, r.name))
    coverage.assign_lineage_groups(species_rows, coverage.load_species_lineages(lineage))
    selected, nonref = coverage.prepare_plot_data(species_rows)
    bars = []
    for group in ('dicot','other','monocot'):
        if group == 'dicot':
            for category in coverage.CATEGORY_ORDER:
                bars.append((f'Non-Phytozome\nDicot ({category})', group,
                             {category:nonref[group][category]}))
        else:
            bars.append((f'Non-Phytozome\n{group.title()}',group,nonref[group]))
    bars += [(r.name,r.lineage_group,{k:getattr(r,k) for k in coverage.CATEGORY_ORDER}) for r in selected]
    return bars, evidence, species_rows


def figure1(fig, args, db):
    """Compose the database-coverage panels and their source tables."""
    bars, evidence, species_rows = sequence_bars(db,args.lineages,args.genomes)
    plotted_entries = sum(sum(counts.values()) for _, _, counts in bars)
    omitted_species = sum(row.phytozome14 and row.total == 1 for row in species_rows)
    table(args.output,'_enzyme_membership',evidence)
    table(args.output,'_species',[vars(r) for r in species_rows])
    totals_a = sorted((sum(counts.values()) for _, _, counts in bars), reverse=True)
    lower_max = max(10, int(np.ceil(totals_a[1] / 10) * 10))
    upper_tick = totals_a[0] // 10 * 10
    broken = upper_tick - lower_max > 10
    lower_height = 2.58
    upper_ticks = [upper_tick, upper_tick + 10]
    upper_min, upper_max = upper_ticks[0] - 2, upper_ticks[-1] + 3
    upper_range = upper_max - upper_min
    if broken:
        inches_per_entry = 2.75 / (lower_max + upper_range)
        lower_height = lower_max * inches_per_entry
    else:
        lower_max = max(10, int(np.ceil((totals_a[0] + 1) / 10) * 10))

    ax = axes(fig, .68, 7.0, 7.27, lower_height)
    top = None
    if broken:
        top = axes(fig, .68, 7.14 + lower_height, 7.27, upper_range * inches_per_entry)
        top.sharex(ax)
        top.set_ylim(upper_min, upper_max)
        top.set_yticks(upper_ticks)
        top.tick_params(axis='y', length=2, pad=2)
        top.tick_params(axis='x', bottom=False, labelbottom=False)
        top.spines['bottom'].set_visible(False)

    reference_start = next((i for i, (name, _, _) in enumerate(bars)
                            if not name.startswith('Non-Phytozome')), len(bars))
    positions = [0, .4, .8, 1.84, 3.28] + [5.62 + i for i in range(len(bars) - 5)]
    divider = None
    if reference_start < len(bars):
        divider = (positions[reference_start - 1] + positions[reference_start]) / 2
    records = []
    for i, (name, group, counts) in enumerate(bars):
        bottom = 0
        for category in coverage.CATEGORY_ORDER:
            value = counts.get(category, 0)
            color = coverage.LINEAGE_COLORS[group] if category == 'unique' else coverage.CATEGORY_COLORS[category]
            if value:
                for target in (ax, top) if broken else (ax,):
                    target.bar(positions[i], value, bottom=bottom, color=color, edgecolor='black',
                               lw=.55, width=.24 if i < 3 else .52)
            records.append(dict(panel='A', order=i, category=name, bucket=category, count=value))
            bottom += value
        if bottom:
            target = top if broken and bottom > lower_max else ax
            target.text(positions[i], bottom + .4, str(bottom), ha='center', va='bottom')
    ax.set_xticks(positions[1:2] + positions[3:],
                  ['Non-Phytozome\nDicot'] + [name for name, _, _ in bars[3:]],
                  rotation=36, ha='right', rotation_mode='anchor')
    for tick in ax.get_xticklabels()[3:]:
        tick.set_fontstyle('italic')
    ax.set(ylabel='Enzyme Entry Count', ylim=(0, lower_max),
           xlim=(-.75, positions[-1] + .75))
    ax.set_yticks(range(0, lower_max + 1, 10))
    ax.tick_params(length=2, pad=2)
    if broken:
        for target, y in ((ax, 1), (top, 0)):
            dy = .04 / (target.get_position().height * fig.get_figheight())
            target.plot([-.004, .004], [y-dy, y+dy], transform=target.transAxes,
                        color='black', lw=.6, clip_on=False)
    header = top if broken else ax
    if divider is not None:
        for target in (ax, top) if broken else (ax,):
            target.axvline(divider, color='#a0a0a0', ls='--', lw=.75, zorder=0,
                           gid='phytozome-divider-' + ('upper' if target is top else 'lower'))
        for offset, align, label in ((-.38, 'right', 'Non-Phytozome'),
                                      (.38, 'left', 'Phytozome 14 Species (>1 entry)')):
            header.text(divider + offset, .94, label, ha=align, va='top',
                        color='#777777', transform=header.get_xaxis_transform())
    header.legend(handles=[Patch(facecolor=color, edgecolor='black', label=label) for color, label in
        [(coverage.LINEAGE_COLORS[g], g.title() + ' Unique Sequence')
         for g in ('dicot', 'monocot', 'other')] +
        [(coverage.CATEGORY_COLORS['redundant'], 'Redundant Sequence'),
         (coverage.CATEGORY_COLORS['no_seq'], 'No Sequence')]],
        frameon=False, loc='upper right', handlelength=.85, handletextpad=.4, labelspacing=.2)
    status=compounds.map_enzyme_sequence_status(db['enzymes'])
    acceptor,donor,missing_a,missing_d=compounds.collect_compound_usage(db['reactions'],db['compounds'],status)
    if missing_a or missing_d:
        raise ValueError(f'Unresolved compound aliases: {missing_a}, {missing_d}')
    names,totals,breaks,donors,dtotals,labels,_,_=compounds.aggregate_compound_counts(
        db['compounds'],acceptor,donor,compounds.load_npclassifier_hierarchy(args.schema))
    ax = axes(fig, .75, 3.39, 7.08, 2.53)
    colors = compounds.load_color_choices(args.colors)
    unclassified_color = colors.setdefault(compounds.UNCLASSIFIED_SUPERCLASS, P.UNCLASSIFIED_GREY)
    names_all = list(donors) + list(names)
    positions = np.arange(len(names_all), dtype=float)
    if donors and names:
        positions[len(donors):] += 1
        separator = (positions[len(donors)-1] + positions[len(donors)]) / 2
        ax.axvline(separator, color='#888888', ls='--', lw=.75, zorder=0, gid='donor-acceptor-divider')
    for i, (x, name) in enumerate(zip(positions, names_all)):
        donor_bar = name in donors
        values = (dtotals if donor_bar else totals)[name]
        seq_color = 'black' if donor_bar else colors.get(name, P.NEUTRAL_GREY)
        bottom = 0
        for channel in compounds.CHANNELS:
            count = values[channel]
            color = seq_color if channel == 'seq_assoc' else 'white'
            if count:
                ax.bar(x, count, bottom=bottom, color=color, edgecolor='black', lw=.55, width=.55)
            records.append(dict(panel='B', order=i, category=name, bucket=channel, count=count))
            if not donor_bar:
                compounds.draw_class_breaks(ax, x, .55, breaks[name][channel], count, 'black', base=bottom)
            bottom += count
        ax.text(x, bottom + .5, str(bottom), ha='center', va='bottom')
    ax.set_xticks(positions, [f'{compounds.DONOR_LABELS.get(n, n.title())} Donors' if n in donors
                              else labels.get(n, n) for n in names_all],
                  rotation=36, ha='right', rotation_mode='anchor')
    max_count = max(sum((dtotals if n in donors else totals)[n].values()) for n in names_all)
    ax.set(ylabel='Unique Compound Count', ylim=(0, max_count * 1.15),
           xlim=(-1, positions[-1] + 1))
    ax.tick_params(length=2, pad=2)
    ax.legend(handles=[compounds.MultiColorLegendPatch(compounds.SEQ_LEGEND_COLORS, 'black'),
                       Patch(facecolor='white', edgecolor='black'),
                       Patch(facecolor=unclassified_color, edgecolor='black'),
                       compounds.ClassBreakLegendPatch()],
              labels=['Compounds associated with a sequenced BAHD (various colors)',
                      'Compounds associated with no sequenced BAHD',
                      'Unclassified compounds (NPClassifier)',
                      'Denotes unique classes within a superclass'],
              handler_map={compounds.MultiColorLegendPatch: compounds.MultiColorLegendHandler(),
                           compounds.ClassBreakLegendPatch: compounds.ClassBreakLegendHandler(),
                           Patch: compounds.SquarePatchHandler()},
              frameon=False, loc='upper right', handletextpad=.6, labelspacing=.48)
    for panel in fig.axes:
        panel.spines[['top', 'right']].set_visible(False)
    letter(fig, 'A', .3, 10.05)
    letter(fig, 'B', .3, 5.98)
    table(args.output,'_bars',records)
    acceptor_counts = {name: sum(counts.values()) for name, counts in totals.items()}
    caption = S.caption(fig, 1, 'BAHD sequence and substrate summary',
        f'(A) BAHD entries by species and sequence status. Phytozome 14 species with multiple entries are shown individually. Omitting '
        f'{omitted_species} single-entry Phytozome species leaves {plotted_entries} of {len(evidence)} '
        'entries plotted. Non-Phytozome entries are grouped by lineage. Sequence status reflects retention after BAHD Pfam screening. Identical proteins from the same species '
        'count once among unique sequences. '
        '(B) Substrate diversity. Donors and acceptors are deduplicated by SMILES. Donors are grouped by donor type and '
        'each acceptor record by one NPClassifier superclass or, when unavailable, a pathway (p). '
        'Any use by a sequenced BAHD places a compound in the sequence-associated segment. '
        'Internal lines separate NPClassifier classes.', top=1.8)
    return dict(n_enzyme_entries=len(evidence), n_plotted_enzyme_entries=plotted_entries,
                n_omitted_single_entry_phytozome_species=omitted_species, n_species=len(species_rows),
                acceptor_counts=acceptor_counts), caption


def reaction_graph(db, *, historical=False):
    """Build the donor–acceptor graph from curated reaction and compound records."""
    superclass, primary = network.extract_superclass_lookup(db['compounds'])
    traits = network.extract_donor_traits(db['compounds'])
    allowed_donors = None
    if not historical:
        allowed_donors = {
            primary[name] for name, record in db['compounds'].items()
            if compounds.is_valid_donor_record(record)
            and traits[primary[name]]['aromatic'] != traits[primary[name]]['aliphatic']
        }
    edges, donor_members, category_members = network.build_donor_superclass_edges(
        db['reactions'], superclass, primary, set(), allowed_donors=allowed_donors,
        reaction_dois=network.build_reaction_doi_lookup(db['enzymes']))
    graph = network.build_graph(edges, traits, donor_members, category_members)
    # Make the assignment of seeded starting positions independent of reaction order.
    ordered = nx.Graph()
    ordered.add_nodes_from(sorted(graph.nodes(data=True), key=lambda item: (
        item[1]['type'] != 'donor', item[0].casefold(), item[0])))
    ordered.add_edges_from(graph.edges(data=True))
    return ordered


def figure2_heatmap(graph, min_degree):
    """Extract the heatmap data matrix and its display-order labels."""
    eligible = {n for n, d in graph.nodes(data=True)
                if d['type'] == 'donor' and graph.degree(n) >= min_degree}
    if not eligible:
        acceptors = sorted(n for n, d in graph.nodes(data=True) if d['type'] == 'acceptor')
        return np.empty((len(acceptors), 0), dtype=int), acceptors, []
    return network.build_heatmap_matrix(graph, donor_filter=eligible)


def reaction_edges(graph):
    """Yield graph edge records with donor and acceptor roles made explicit."""
    for left, right, data in graph.edges(data=True):
        donor, acceptor = (left, right) if graph.nodes[left]['type'] == 'donor' else (right, left)
        yield dict(donor=donor, acceptor=acceptor, **data)


def ellipse_coordinates(points, params):
    """Express points in the ellipse's unit-circle coordinates."""
    cx, cy, rx, ry, angle = params
    c, s = np.cos(angle), np.sin(angle)
    return ((points - (cx, cy)) @ ((c, -s), (s, c))) / (rx, ry)


def ellipse_edge_intervals(endpoints):
    """Clip the donor-to-acceptor edge parameters to the inside of a unit circle."""
    start, end = endpoints.transpose(1, 0, 2)
    delta = end - start
    a = np.sum(delta**2, axis=1)
    b = np.sum(start * delta, axis=1)
    c = np.sum(start**2, axis=1) - 1
    midpoint = np.divide(-b, a, out=np.zeros_like(a), where=a > 0)
    half_width = np.divide(np.sqrt(np.maximum(b*b - a*c, 0)), a,
                           out=np.zeros_like(a), where=a > 0)
    first = np.clip(midpoint - half_width, 0, 1)
    last = np.clip(midpoint + half_width, 0, 1)
    last[(a == 0) & (c < 0)] = 1
    return first, last


def reference_ellipses(graph, pos):
    """Fit dashed ovals to the nodes and edge segments highlighted in the preprint."""
    reference = pd.read_csv(FIGURE2_ELLIPSE_OVERLAP, sep='\t').set_index(['donor', 'acceptor'])
    edges = [(e['donor'], e['acceptor']) for e in reaction_edges(graph)]
    endpoints = np.array([[pos[donor], pos[acceptor]] for donor, acceptor in edges])
    for group in ('acetyl', 'phenolic'):
        intervals = reference[[f'{group}_start', f'{group}_end']].dropna()
        members = sorted((set(intervals.index.get_level_values('donor')[intervals.iloc[:, 0] == 0]) |
                          set(intervals.index.get_level_values('acceptor')[intervals.iloc[:, 1] == 1]))
                         & pos.keys())
        if len(members) < 3:
            continue
        inside = np.array([pos[node] for node in members])
        outside = np.array([pos[node] for node in sorted(pos.keys() - set(members))]).reshape(-1, 2)
        ref_start, ref_end = intervals.reindex(edges).fillna(0).to_numpy().T
        ref_length = ref_end - ref_start
        span = max(np.ptp(inside, axis=0).max(), .08)

        def loss(params):
            inner = np.linalg.norm(ellipse_coordinates(inside, params), axis=1)
            outer = np.linalg.norm(ellipse_coordinates(outside, params), axis=1)
            start, end = ellipse_edge_intervals(ellipse_coordinates(endpoints, params))
            shared = np.maximum(0, np.minimum(end, ref_end) - np.maximum(start, ref_start))
            # Favor the original node membership, then match the actual part of each edge.
            segment_error = end - start + ref_length - 2 * shared
            return (10000 * np.square(np.maximum(0, inner - .97)).sum()
                    + 6000 * np.square(np.maximum(0, 1.03 - outer)).sum()
                    + np.square(segment_error).sum()
                    + .4 * np.prod(params[2:4]) / span**2)

        bounds = [(c - span, c + span) for c in inside.mean(axis=0)]
        bounds += [(.025, 1.4 * span)] * 2 + [(0, np.pi)]
        center_x, center_y, rx, ry, angle = differential_evolution(
            loss, bounds, seed=0, popsize=12, maxiter=220, tol=1e-6).x
        yield dict(group=group, members=members,
                   internal_edge_weight=int(graph.subgraph(members).size(weight='weight')),
                   center=[center_x, center_y], diameters=[2 * rx, 2 * ry],
                   angle=float(np.degrees(angle)))


def label_reaction_donors(ax, donors, pos, node_areas):
    """Open space around the node labels and keep their leaders on the right markers."""
    fig = ax.figure
    renderer = fig.canvas.get_renderer()
    point = fig.dpi / 72
    centers = ax.transData.transform(list(pos.values())) / point
    node_indices = {node: i for i, node in enumerate(pos)}
    radii = np.sqrt([node_areas[node] for node in pos]) / 2 + .6
    marker_priority = np.where(radii < 5.5, 2, 1)
    panel = ax.bbox.extents / point
    angles = np.arange(32) * np.pi / 16
    directions = np.column_stack((np.cos(angles), np.sin(angles))).round(12)
    options = {}
    for donor in donors:
        label = ax.annotate(donor, pos[donor], xytext=(0, 0), textcoords='offset points',
                            fontsize=4.5, color='#222222', zorder=5, parse_math=False,
                            gid='embedded-donor-' + donor)
        size = np.array(label.get_window_extent(renderer).size) / point
        center = ax.transData.transform(pos[donor]) / point
        candidates = []
        for distance in (7.5, 9.5, 12, 16, 21, 27, 34, 42, 52, 65):
            for unit in directions:
                dx, dy = unit
                anchor = center + unit * distance
                x_align = .5 if dx == 0 else float(dx < 0)
                y_align = .5 if dx != 0 else float(dy < 0)
                low = anchor - size * [x_align, y_align] - .65
                high = low + size + 1.3
                if np.any(low < panel[:2]) or np.any(high > panel[2:]):
                    continue
                marker_hits = np.count_nonzero(
                    np.linalg.norm(centers - np.clip(centers, low, high), axis=1) < radii)
                start, end = center + 5 * unit, anchor - unit
                projection = np.clip((centers - center) @ unit, 5, distance - 1)
                clearance = np.linalg.norm(centers - center - projection[:, None] * unit, axis=1)
                clearance[node_indices[donor]] = radii[node_indices[donor]]
                leader_overlap = np.maximum(0, radii - clearance - .15) @ marker_priority
                candidates.append((marker_hits, leader_overlap, distance, Bbox([low, high]),
                                   PlotPath([start, end]), unit, (x_align, y_align)))
        options[donor] = label, candidates

    placed = {}

    def placement_cost(candidate):
        markers, overlap, distance, box, line, _, _ = candidate
        label_hits = sum(box.overlaps(other_box) or line.intersects_bbox(other_box)
                         or other_line.intersects_bbox(box) for other_box, other_line in placed.values())
        crossings = sum(line.intersects_path(other_line, filled=False) for _, other_line in placed.values())
        return (label_hits + markers, 3 * overlap + 24 * crossings + .05 * distance)

    # Start with the most crowded donors so their short, clear routes are still available.
    order = sorted(options, key=lambda donor: sum(
        not (markers or overlap) and distance <= 16
        for markers, overlap, distance, *_ in options[donor][1]))
    chosen = {}
    for sweep in (order, reversed(order), order):
        for donor in sweep:
            _, candidates = options[donor]
            if candidates:
                placed.pop(donor, None)
                chosen[donor] = min(candidates, key=placement_cost)
                placed[donor] = chosen[donor][3:5]

    # Two crossing leaders can need new positions together to keep both labels clear.
    for left, right in combinations(chosen, 2):
        if not placed[left][1].intersects_path(placed[right][1], filled=False):
            continue
        placed.pop(left)
        placed.pop(right)
        shortlist = [(placement_cost(candidate), candidate) for candidate in options[left][1]]
        shortlist.sort(key=lambda entry: entry[0])
        right_options = sorted(options[right][1], key=placement_cost)[:24]
        best = (float('inf'), float('inf'))
        for left_cost, left_choice in shortlist[:24]:
            placed[left] = left_choice[3:5]
            right_choice = min(right_options, key=placement_cost)
            right_cost = placement_cost(right_choice)
            cost = (left_cost[0] + right_cost[0], left_cost[1] + right_cost[1])
            if cost < best:
                best = cost
                chosen[left], chosen[right] = left_choice, right_choice
        placed[left], placed[right] = chosen[left][3:5], chosen[right][3:5]

    for donor, (label, _) in options.items():
        if donor not in chosen:
            label.set_position((0, 7.5))
            label.set_ha('center')
            continue
        _, _, distance, _, _, unit, (x_align, y_align) = chosen[donor]
        arrow = dict(arrowstyle='-', color='#424242', lw=.45, shrinkA=1, shrinkB=5.0,
                     relpos=(x_align, y_align))
        # Recreate the annotation with the chosen line so the text stays editable.
        label.remove()
        ax.annotate(donor, pos[donor], xytext=unit * distance, textcoords='offset points',
                    ha={0: 'left', .5: 'center', 1: 'right'}[x_align],
                    va={0: 'bottom', .5: 'center', 1: 'top'}[y_align],
                    fontsize=4.5, color='#222222', zorder=5, parse_math=False,
                    bbox=dict(boxstyle='square,pad=.10', facecolor='white', edgecolor='none', alpha=.90),
                    arrowprops=arrow, gid='embedded-donor-' + donor)


def donor_marker_color(info):
    if info['aromatic']:
        return 'white'
    return 'black' if info['aliphatic'] else P.NEUTRAL_GREY


def figure2(fig, args, graph, *, historical=False):
    """Compose the reaction-network and heatmap panels from the calculated graph."""
    matrix, acceptors, donors = figure2_heatmap(graph, args.heatmap_min_degree)
    if not donors:
        raise ValueError(f'No donors meet the Figure 2 degree threshold of {args.heatmap_min_degree}')
    row_order, row_linkage = network.hierarchical_axis_order(matrix, acceptors)
    col_order, col_linkage = network.hierarchical_axis_order(matrix.T, donors)
    matrix = matrix[np.ix_(row_order, col_order)]
    rows = [acceptors[i] for i in row_order]
    cols = [donors[i] for i in col_order]
    table(args.output, '_heatmap', [dict(acceptor=a, donor=d, count=int(matrix[i, j]))
          for i, a in enumerate(rows) for j, d in enumerate(cols)])

    ax = axes(fig, 2.43, 7.19, 4.63, 3.04)
    vmax = max(2, int(matrix.max()))
    image = ax.pcolormesh(np.ma.masked_equal(matrix, 0), cmap=network.HEATMAP_COLORMAP,
                          norm=LogNorm(1, vmax), edgecolors='#d0d0d0', lw=.25)
    ax.set_ylim(len(rows), 0)
    ax.set_xticks(np.arange(len(cols)) + .5, cols, rotation=36, ha='right',
                  rotation_mode='anchor', color='black')
    ax.set_yticks(np.arange(len(rows)) + .5, rows)
    ax.tick_params(length=1.7, pad=2)
    ax.tick_params(axis='x', pad=13)
    marker_row = offset_copy(ax.get_xaxis_transform(), fig=fig, y=-7.5, units='points')
    ax.scatter(np.arange(len(cols)) + .5, np.zeros(len(cols)), transform=marker_row,
               s=44, facecolors=[donor_marker_color(graph.nodes[n]) for n in cols],
               edgecolors='black', linewidths=1.05, clip_on=False, gid='heatmap-donor-symbols')
    ax.set_xlabel('Donor Compound', ha='center', va='top')
    ax.set_ylabel('Acceptor category')
    ax.yaxis.set_label_coords(-.445, .5)
    cb = fig.colorbar(image, cax=axes(fig, 7.76, 7.19, .19, 3.44))
    ticks = np.unique(np.rint(np.geomspace(1, vmax, 5)).astype(int))
    cb.set_ticks(ticks, labels=list(map(str, ticks)))
    cb.ax.yaxis.set_minor_locator(NullLocator())
    cb.ax.tick_params(length=2, pad=2)
    cb.set_label('Unique Acceptor Names', rotation=270, labelpad=9)
    below_gradient = offset_copy(cb.ax.transAxes, fig=fig, y=-18, units='points')
    ax.xaxis.set_label_coords(.5, 0, transform=below_gradient)
    network._plot_scaled_dendrogram(axes(fig, 2.43, 10.27, 4.63, .36), col_linkage,
                                    orientation='top', leaf_count=len(cols), invert_vertical=True)
    network._plot_scaled_dendrogram(axes(fig, 7.13, 7.19, .55, 3.04), row_linkage,
                                    orientation='right', leaf_count=len(rows))

    pos = nx.spring_layout(graph, seed=FIGURE2_LAYOUT_SEED, iterations=1000,
                           weight='weight', method='energy', k=1, gravity=1)
    ax = axes(fig, .30, 2.03, 5.45, 3.94)
    ax.axis('off')
    colors = network.load_color_choices(args.colors)
    singleton_tags = {n: i for i, n in enumerate(sorted(n for n in acceptors
                      if graph.nodes[n]['unique_compounds'] == 1), start=1)}
    acceptor_colors = {
        n: P.UNCLASSIFIED_GREY if n == network.UNCLASSIFIED_SUPERCLASS else
        '#d9d9d9' if n in singleton_tags else
        colors.get(n, colors.get(n.removesuffix(network.PATHWAY_SUFFIX), P.NEUTRAL_GREY))
        for n in acceptors
    }
    nx.draw_networkx_edges(graph, pos, ax=ax, edge_color='#aaaaaa', alpha=.38,
                           width=[.64 + .24 * d['weight'] for _, _, d in graph.edges(data=True)])
    base_area, area_per_additional_compound = 85, 8
    node_areas = {}
    for node, info in graph.nodes(data=True):
        donor = info['type'] == 'donor'
        color = donor_marker_color(info) if donor else acceptor_colors[node]
        count = 1 if donor else info['unique_compounds']
        node_areas[node] = base_area + area_per_additional_compound * (count - 1)
        ax.scatter(*pos[node], s=node_areas[node], c=color, edgecolors='black', lw=1.2,
                   zorder=3.1 if donor else 3)
        if node in singleton_tags:
            ax.text(*pos[node], str(singleton_tags[node]), ha='center', va='center',
                    fontsize=4.5, zorder=4, gid='embedded-node-' + str(singleton_tags[node]))
    lower = np.min(list(pos.values()), axis=0) - .055
    upper = np.max(list(pos.values()), axis=0) + .055
    # Orient the plot with the phenolic highlight below the acetyl highlight.
    ax.set(xlim=(upper[0], lower[0]), ylim=(upper[1], lower[1]))
    communities = list(reference_ellipses(graph, pos))
    for i, ellipse in enumerate(communities, start=1):
        ax.add_patch(Ellipse(ellipse['center'], *ellipse['diameters'], angle=ellipse['angle'],
                             facecolor='none', edgecolor='#ed1c24', lw=.9, ls=(0, (1, 2)),
                             zorder=2, gid=f'network-cluster-{i}'))

    fig.canvas.draw()
    label_reaction_donors(ax, donors, pos, node_areas)

    order = sorted(acceptors, key=lambda n: (n == network.UNCLASSIFIED_SUPERCLASS,
                   n in singleton_tags, -graph.nodes[n]['unique_compounds'], n.casefold()))
    legend_entries = [('Aliphatic Donors', 'black'), ('Aromatic Donors', 'white')]
    if any(not (d['aromatic'] or d['aliphatic']) for _, d in graph.nodes(data=True) if d['type'] == 'donor'):
        legend_entries.append(('Donor-type unassigned', P.NEUTRAL_GREY))
    legend_entries += [(f'{n} ({singleton_tags[n]})' if n in singleton_tags else n,
                        acceptor_colors[n]) for n in order]
    handles = [Line2D([], [], marker='o', ls='', markerfacecolor=color, markeredgecolor='black',
                      markersize=5.5, label=label) for label, color in legend_entries]
    fig.legend(handles=handles, loc='center left', bbox_to_anchor=(5.8/8.5, 3.93/11),
               frameon=True, fancybox=False, handlelength=.75, handletextpad=.65,
               labelspacing=.08, borderpad=.3, borderaxespad=0)
    table(args.output, '_nodes', [
        dict(node=n, x=float(pos[n][0]), y=float(pos[n][1]), marker_area_pt2=node_areas[n], **d)
        for n, d in graph.nodes(data=True)
    ])
    table(args.output, '_edges', list(reaction_edges(graph)))
    letter(fig, 'A', .3, 10.51)
    letter(fig, 'B', .3, 6.08)
    acceptor_counts = {name: graph.nodes[name]['unique_compounds'] for name in acceptors}
    title = 'BAHD Reaction Space'
    introduction = ''
    donor_symbols = 'Filled black circles mark aliphatic donors, and open circles mark aromatic donors. '
    if historical:
        title += ' (historical comparison)'
        introduction = (f'The archived {args.db.name} snapshot yields {graph.number_of_edges()} '
                        'donor–category edges. ')
        donor_symbols += 'Gray donor markers indicate an unassigned type. '
    caption = S.caption(fig, 2, title,
        introduction + '(A) BAHD reaction heatmap. The donor–acceptor matrix counts distinct '
        'acceptor names for each donor–category pair after compound aliases are mapped to their primary names. Rows and columns were independently '
        'clustered by presence or absence. Counts were '
        'logarithmically normalized for color mapping, with zeros shown in white. '
        f'Only donors connected to at least {args.heatmap_min_degree} acceptor categories are shown, '
        'and the same donors are labeled in panel B. ' + donor_symbols +
        '(B) BAHD reaction network. Donor nodes represent individual donor compounds, and acceptor '
        'nodes represent NPClassifier superclasses or pathway fallbacks, denoted by (p). Edges show '
        'observed donor–acceptor relationships. Edge width scales linearly with '
        'the number of unique acceptor names for each donor–category pair. Acceptor node area increases with the '
        'number of unique acceptor names in each category. Categories with a single acceptor name '
        'are numbered and shown in light gray. Red dashed ovals highlight two major reaction-pair '
        'clusters.', top=1.85)
    return dict(n_nodes=graph.number_of_nodes(), n_edges=graph.number_of_edges(),
                layout_seed=FIGURE2_LAYOUT_SEED, all_components=True,
                heatmap_min_donor_degree=args.heatmap_min_degree, free_coa_excluded=True,
                historical_comparison=historical, acceptor_counts=acceptor_counts,
                highlighted_communities=communities), caption


def compare_figure2(graph, baseline, args):
    """Compare graph edges, plotted heatmap counts, and dendrogram heights."""
    from scipy.cluster.hierarchy import cophenet
    from scipy.spatial.distance import squareform

    previous_edges, current_edges = [
        {(row['donor'], row['acceptor']): set(row['compounds']) for row in reaction_edges(g)}
        for g in (baseline, graph)
    ]
    changes = []
    for key in sorted(previous_edges.keys() | current_edges.keys()):
        old, new = previous_edges.get(key, set()), current_edges.get(key, set())
        if old != new:
            status = 'added' if not old else 'removed' if not new else 'updated'
            changes.append(dict(donor=key[0], acceptor=key[1], status=status,
                                baseline_count=len(old), current_count=len(new),
                                delta=len(new) - len(old),
                                compounds_added=json.dumps(sorted(new - old)),
                                compounds_removed=json.dumps(sorted(old - new))))
    columns = ['donor', 'acceptor', 'status', 'baseline_count', 'current_count',
               'delta', 'compounds_added', 'compounds_removed']
    table(args.output, '_edge_changes', pd.DataFrame(changes, columns=columns))

    old_matrix, old_rows, old_cols = figure2_heatmap(baseline, args.heatmap_min_degree)
    new_matrix, new_rows, new_cols = figure2_heatmap(graph, args.heatmap_min_degree)
    shared_rows = sorted(set(old_rows) & set(new_rows))
    shared_cols = sorted(set(old_cols) & set(new_cols))
    old_cells = old_matrix[np.ix_([old_rows.index(n) for n in shared_rows],
                                 [old_cols.index(n) for n in shared_cols])]
    new_cells = new_matrix[np.ix_([new_rows.index(n) for n in shared_rows],
                                 [new_cols.index(n) for n in shared_cols])]

    def merge_distances(matrix, labels, shared):
        if len(shared) < 2 or not matrix.size:
            return None
        _, linkage = network.hierarchical_axis_order(matrix, labels)
        index = [labels.index(label) for label in shared]
        return squareform(squareform(cophenet(linkage))[np.ix_(index, index)])

    def cluster_change(old, old_labels, new, new_labels, shared):
        distances_before = merge_distances(old, old_labels, shared)
        distances_after = merge_distances(new, new_labels, shared)
        if distances_before is None or distances_after is None:
            return dict(shared_labels=len(shared), compared_pairs=0, changed_merge_distances=0)
        return dict(shared_labels=len(shared), compared_pairs=len(distances_before),
                    changed_merge_distances=int((~np.isclose(distances_before, distances_after)).sum()))

    def totals(g):
        counts = Counter(data['type'] for _, data in g.nodes(data=True))
        return dict(donors=counts['donor'], acceptors=counts['acceptor'], edges=g.number_of_edges())

    report = dict(
        baseline=totals(baseline), current=totals(graph),
        baseline_donor_rule='historical inclusion, including unassigned donors',
        current_donor_rule='recorded donor role and one assigned donor type',
        edge_changes=dict(Counter(row['status'] for row in changes)),
        shared_edges_with_count_changes=sum(row['status'] == 'updated' and row['delta'] != 0
                                            for row in changes),
        heatmap_min_donor_degree=args.heatmap_min_degree,
        heatmap=dict(baseline_shape=list(old_matrix.shape), current_shape=list(new_matrix.shape),
                     donors_added=sorted(set(new_cols) - set(old_cols)),
                     donors_removed=sorted(set(old_cols) - set(new_cols)),
                     acceptors_added=sorted(set(new_rows) - set(old_rows)),
                     acceptors_removed=sorted(set(old_rows) - set(new_rows)),
                     shared_cells=old_cells.size, shared_cells_changed=int((old_cells != new_cells).sum()),
                     shared_cells_with_presence_change=int(((old_cells > 0) != (new_cells > 0)).sum())),
        donor_clustering=cluster_change(old_matrix.T, old_cols, new_matrix.T, new_cols, shared_cols),
        acceptor_clustering=cluster_change(old_matrix, old_rows, new_matrix, new_rows, shared_rows),
        source_sha256={S.source_name(p): hashlib.sha256(p.read_bytes()).hexdigest()
                       for p in (args.compare_db, args.db)},
    )
    target = args.output.with_name(args.output.stem + '_comparison.json')
    target.write_text(json.dumps(report, indent=2) + '\n')


def taxonomy_example(fig, args, ogs):
    organism = 'Solanum lycopersicum'
    lineages = pd.read_csv(args.lineages, sep='\t', keep_default_na=False)
    matches = lineages[lineages.BINOMIAL_NAME == organism]
    if len(matches) != 1:
        raise ValueError(f'Ambiguous taxonomy example: {organism}')
    row = matches.iloc[0]
    path = [(rank, row[rank.upper()]) for rank in reversed(orthology.LINEAGE_LEVELS)
            if row[rank.upper()] not in ('NA', '')]
    prefix = row.FOUR_LETTER_NAME + '_'
    membership = Counter()
    for entry in ogs.values():
        if not entry.get('char_enz'):
            membership[entry['narrowest_common_lineage']] += sum(
                member.startswith(prefix) for member in entry.get('unchar_enz', []))
    table(args.output, '_taxonomy_example', [dict(rank=rank, taxon=taxon,
          n_sequences_in_uncharacterized_ogs=membership[taxon]) for rank, taxon in path])

    # Reference bounds run from the root to the tips, excluding their labels.
    ax = axes(fig, 182.19 / 72, 482.65 / 72, 65.13 / 72, 142.56 / 72)
    tip_x = len(path) + 1
    ax.set(xlim=(0, tip_x), ylim=(max(1, len(path) - 1), 0))
    ax.axis('off')

    # Each split is midway between its taxon tip and the remaining subtree.
    node_rows = list(range(len(path)))
    for i in range(len(path) - 2, -1, -1):
        node_rows[i] = (i + node_rows[i + 1]) / 2
    ax.plot([0, 1], [node_rows[0], node_rows[0]], c='black', lw=.65, clip_on=False)
    for i, (rank, taxon) in enumerate(path):
        node_x = i + 1
        if i + 1 < len(path):
            next_row = node_rows[i + 1]
            ax.plot([tip_x, node_x, node_x, node_x + 1], [i, i, next_row, next_row],
                    c='black', lw=.65, clip_on=False)
        else:
            ax.plot([node_x, tip_x], [i, i], c='black', lw=.65, clip_on=False)
        species = rank == 'binomial_name'
        ax.annotate('S. lycopersicum' if species else taxon, (tip_x, i),
                    xytext=(1.54, -2.21) if species else (2.16, -2.59), textcoords='offset points',
                    annotation_clip=False, ha='left', va='baseline', fontsize=6.4,
                    fontstyle='italic' if rank in {'binomial_name', 'genus'} else 'normal',
                    gid=f'embedded-taxon-{i}')
        ax.annotate(str(membership[taxon]), (node_x, node_rows[i]),
                    xytext=FIGURE4_TAXON_COUNT_OFFSETS.get(rank, (-1.45, -7.39)),
                    textcoords='offset points', annotation_clip=False, ha='right', va='baseline',
                    fontsize=6.4, gid=f'embedded-taxon-count-{i}')
    letter(fig, 'B', 171.64 / 72, 8.64)
    return organism


def figure4(fig, args):
    """Compose the orthogroup summaries and supplied experimental artwork."""
    ogs = orthology.load_orthogroups(args.og_db)
    lookup = orthology.build_lineage_lookup(args.lineages)
    counts, _, lineage_counts = orthology.count_ogs_by_lineage_level(ogs, lookup)
    levels = [level for level in orthology.LINEAGE_LEVELS + ['unknown'] if sum(counts[level].values())]
    labels = [level.replace('clade', 'Level ') if level.startswith('clade')
              else orthology.LINEAGE_LABELS[level] for level in levels]
    records = [dict(orthogroup=oid, lineage=e['narrowest_common_lineage'],
                    level=lookup.get(orthology._normalize(e['narrowest_common_lineage']), 'unknown'),
                    n_char=len(e.get('char_enz', [])),
                    n_total=len(e.get('char_enz', [])) + len(e.get('unchar_enz', [])))
               for oid, e in ogs.items()]
    frame = table(args.output, '_orthogroups', records)
    ax = axes(fig, 1.49, 6.56, 2.65, 3.44)
    count_max = frame.groupby('level').size().max()
    barrows = []
    for i, level in enumerate(levels):
        total = sum(counts[level].values())
        pct = 100 * counts[level]['char'] / total
        left = 0
        top = orthology._top_lineages_for_level(lineage_counts.get(level, {}), total)
        # Preserve the reference color order for ties among the highlighted lineages.
        tie_order = FIGURE4_TIED_LINEAGE_ORDER.get(level, ())
        tie_rank = {name: rank for rank, name in enumerate(tie_order)}
        top.sort(key=lambda item: (-sum(item[1].values()), tie_rank.get(item[0], len(tie_order))))
        centers = []
        for j, (name, count) in enumerate(top):
            size = sum(count.values())
            ax.barh(i, size, left=left, height=.38, color=orthology.TOP_COLORS[j], edgecolor='black', lw=.65)
            centers.append(left + size / 2)
            barrows.append(dict(level=level, lineage=name, count=size, n_characterized=count['char']))
            left += size
        ax.barh(i, total-left, left=left, height=.38, color='#eeeeee', edgecolor='black', lw=.65)
        barrows.append(dict(level=level, lineage='Other', count=total-left,
                            n_characterized=counts[level]['char']-sum(c['char'] for _, c in top)))

        callouts = FIGURE4_CALLOUTS.get(level, ())
        for j, ((name, _), center) in enumerate(zip(top, centers)):
            if j < len(callouts):
                reference_x, offset = callouts[j]
                label_x = reference_x / 203 * count_max
            else:
                label_x, offset = (max(center + 4, 5) + j * (.10 * count_max), .40 + .18 * j)
            ax.annotate(name, xy=(center, i), xytext=(label_x, i + offset),
                        ha='left', va='center', fontsize=6.25,
                        fontstyle='italic' if level in {'binomial_name', 'genus'} else 'normal',
                        gid=f'embedded-lineage-{i}-{j}',
                        arrowprops=dict(arrowstyle='-', lw=.75, shrinkA=0, shrinkB=0,
                                        relpos=(0, .5)))
        ax.annotate(f'{total} ({pct:.1f}%)', xy=(total, i), xytext=(2, 0),
                    textcoords='offset points', ha='left', va='center',
                    fontsize=6.25, gid=f'embedded-total-{i}')
    ax.set_yticks(range(len(levels)), labels)
    ax.tick_params(axis='y', pad=2, length=2)
    ax.set_ylim(len(levels) - .28, -.70)
    ax.set_xlim(0, count_max * 1.15)
    ax.xaxis.tick_top()
    ax.xaxis.set_label_position('top')
    ax.set_xlabel('OG Count', labelpad=2)
    ax.tick_params(axis='x', length=2, pad=1)
    ax.spines[['right', 'bottom']].set_visible(False)
    table(args.output, '_og_bar_segments', barrows)

    raw = pd.read_csv(args.pid, sep='\t')
    if raw.og.duplicated().any() or set(raw.og) != set(ogs):
        raise ValueError('PID/OG identifier mismatch')
    merged = frame.merge(raw, left_on='orthogroup', right_on='og', validate='one_to_one', suffixes=('', '_pid'))
    if not (merged.n_total == merged.n_total_pid).all() or not (merged.n_char == merged.n_char_pid).all():
        raise ValueError('Stale PID membership counts')
    if not merged.mean_pid_all.dropna().between(0, 1).all():
        raise ValueError('Invalid PID range')
    ax = axes(fig, 4.88, 6.61, 2.24, 3.39)
    cmap = P.plasma_cmap().reversed()
    norm = Normalize(0, 100)
    expanded = {'binomial_name', 'family', 'clade3', 'clade4', 'clade5'}
    weights = [.75 if level not in expanded else 1.25 for level in levels]
    edges = np.r_[0, np.cumsum(weights)]
    centers = (edges[:-1] + edges[1:]) / 2
    for edge in edges[1:-1]:
        ax.axhline(edge, color='#c7c7c7', lw=.55, zorder=0)
    positions = []
    for i, level in enumerate(levels):
        sub = merged[(merged.level == level) & merged.mean_pid_all.notna()]
        for _, bucket in sub.groupby(np.floor(sub.mean_pid_all / .02).astype(int)):
            swarm = bucket.sort_values(['mean_pid_all', 'orthogroup'])
            offset_step = min(.065, .35 * weights[i] / max(1, len(swarm) // 2))
            for j, row in enumerate(swarm.itertuples()):
                offset = ((j + 1) // 2) * offset_step * (1 if j % 2 else -1)
                y = centers[i] + offset
                pct = 100 * row.n_char / row.n_total
                ax.scatter(row.mean_pid_all, y, s=orthology._size_from_n_total(row.n_total, 2.8, 'sqrt'),
                           c=[cmap(norm(pct))] if row.n_char else ['#bdbdbd'], edgecolors='black', lw=.36,
                           zorder=3 if row.n_char else 2)
                positions.append(dict(orthogroup=row.orthogroup, mean_pairwise_identity=row.mean_pid_all,
                                      y=y, percent_characterized=pct))
    identity_limits = (.25, 1.02)
    ax.set(xlim=identity_limits, ylim=(edges[-1], 0), xlabel='Mean Pairwise Identity')
    ax.xaxis.tick_top()
    ax.xaxis.set_label_position('top')
    ax.set_xticks([.25, .50, .75, 1.00], ['0.25', '0.50', '0.75', '1.00'])
    ax.set_yticks(centers, labels)
    ax.tick_params(length=2, pad=1.5)
    ax.legend(handles=[Line2D([], [], marker='o', ls='', markerfacecolor=color, markeredgecolor='black',
                             markeredgewidth=.5, markersize=5, label=label)
                       for color, label in [('#bdbdbd', 'Uncharacterized OG'), (cmap(1.0), 'Characterized OG')]],
              loc='lower right', frameon=True, edgecolor='white', framealpha=.9,
              handlelength=.65, handletextpad=.4, borderpad=.15, labelspacing=.2)
    cb = fig.colorbar(plt.cm.ScalarMappable(norm=norm, cmap=cmap), cax=axes(fig, 7.41, 7.27, .12, 2.07))
    cb.set_label('% Characterized', labelpad=4)
    cb.ax.yaxis.set_major_formatter(PercentFormatter(100))
    cb.ax.tick_params(length=2, pad=2)
    table(args.output, '_plotted_og_points', positions)
    table(args.output, '_unmeasured_ogs', merged[merged.mean_pid_all.isna()])

    organism = taxonomy_example(fig, args, ogs)
    letter(fig, 'A', 1.08, 10.19)
    letter(fig, 'C', 4.41, 10.19)
    caption = S.caption(
        fig, 4, 'BAHD orthologous groups and assays',
        '(A) Orthologous group (OG) counts by narrowest common lineage. Colored segments and '
        'callouts identify the most frequent lineages within each rank. Each bar ends with the '
        'total OG count and the percentage of OGs with characterized members. '
        f'(B) Taxonomy of {organism}. Numbers give its sequences in uncharacterized OGs with the '
        'indicated narrowest common lineage. '
        '(C) Mean pairwise sequence identity within each OG, calculated from MMseqs2 alignments '
        'with no minimum coverage requirement. Color gives the percentage of sequences '
        'in the OG that are characterized, and marker area scales with the square root of OG size. '
        f'The {int(merged.mean_pid_all.isna().sum())} OGs without a measured identity are omitted. '
        'SlSpmHT product chromatograms show (D) diferuloyl spermine and (E) feruloyl spermidine '
        '(quantifier ion m/z 177.0546 for both). ZmPHT product chromatograms show (F) feruloyl '
        'agmatine (m/z 177.0538) and (G) feruloyl putrescine (m/z 177.0537). Dashed guides indicate '
        'the offset between traces.',
        top=2.35,
    )
    return dict(n_orthogroups=len(frame), n_measured=len(positions), taxonomy_example=organism,
                mean_pairwise_identity_x_limits=identity_limits,
                assay_artwork=S.source_name(args.assays)), caption


def main(number):
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--db',type=Path,help=f'Enzyme database (default: {S.source_name(MANUSCRIPT_DB)}).')
    parser.add_argument('--og-db',type=Path,default=ROOT/'data/orthology/BAHDv8_OG.json')
    parser.add_argument('--lineages',type=Path,default=ROOT/'data/orthology/BAHDv8_species_lineages.tsv')
    parser.add_argument('--genomes',type=Path,default=ROOT/'data/reference/phytozome_14_genomes.txt')
    parser.add_argument('--schema',type=Path,default=ROOT/'data/reference/npclassifier_schema.json')
    parser.add_argument('--colors',type=Path,default=ROOT/'data/viz/color_choices.json')
    parser.add_argument('--pid',type=Path,default=ROOT/'data/phylo/iTOL_tree_annotation/BAHDv8_og_pid.tsv')
    parser.add_argument('--assays',type=Path,default=ROOT/'data/viz/assays/figure4_assays.pdf')
    parser.add_argument('--output',type=Path)
    parser.add_argument('--font-dir',type=Path)
    parser.add_argument('--heatmap-min-degree',type=int,default=3)
    if number == 2:
        comparison = parser.add_mutually_exclusive_group()
        comparison.add_argument('--compare-db', type=Path,
                                help='Compare with an archived graph using historical donor inclusion.')
        comparison.add_argument('--historical', action='store_true',
                                help='Render a labeled historical comparison from the supplied --db.')
    parser.add_argument('--dpi',type=int,default=300)
    args = parser.parse_args()
    historical = number == 2 and args.historical
    if historical and args.db is None:
        parser.error('--historical requires an explicit --db')
    args.db = args.db or MANUSCRIPT_DB
    default_output = 'figure2_historical.pdf' if historical else f'figure{number}.pdf'
    args.output = (args.output or S.OUT / default_output).resolve()
    args.output.parent.mkdir(parents=True, exist_ok=True)
    fonts=S.configure(args.font_dir);fig=plt.figure(figsize=S.PAGE)
    sources = [Path(__file__), Path(S.__file__), Path(P.__file__)]
    if number == 4:
        meta, caption = figure4(fig, args)
    else:
        db = json.loads(args.db.read_text())
        if number == 1:
            meta, caption = figure1(fig, args, db)
        else:
            graph = reaction_graph(db, historical=historical)
            meta, caption = figure2(fig, args, graph, historical=historical)
            if args.compare_db is not None:
                baseline = reaction_graph(json.loads(args.compare_db.read_text()), historical=True)
                compare_figure2(graph, baseline, args)
        sources += [args.db, args.colors]
    sources += ({1:[args.genomes,args.lineages,args.schema,Path(summary.__file__),Path(coverage.__file__),Path(compounds.__file__)],2:[Path(network.__file__),Path(compounds.__file__),FIGURE2_ELLIPSE_OVERLAP],4:[args.og_db,args.lineages,args.pid,Path(orthology.__file__),args.assays]}[number])
    meta.update(figure=number,font_files=fonts,data_mode='direct numerical database reads; original analysis functions',caption=caption)
    S.save(fig,args.output,meta,caption,sources=sources,dpi=args.dpi)
    if number==4:
        import fitz
        with fitz.open(args.output) as base, fitz.open(args.assays) as art:
            if len(art) != 4:
                raise ValueError('Figure 4 requires four assay panels in D–G order')
            positions = [(1.15, 4.69), (4.31, 4.75), (1.19, 2.94), (4.31, 2.94)]
            for page, (x, y) in zip(art, positions, strict=True):
                # Work in the source page's coordinates so the chromatogram and
                # its axis title scale together. The supplied labels are outlined.
                page.draw_rect(fitz.Rect(0, 17, 28, 92), color=None, fill=(1, 1, 1))
                axis_font = fitz.Font(fontfile=fonts['normal_normal'])
                exponent = ('7', '4', '7', '7')[page.number]
                for offset, runs in ((12, [('Relative', 8, 0)]),
                                     (23, [('intensity (×10', 8, 0), (exponent, 6, -3), (')', 8, 0)])):
                    baseline = 53 + sum(axis_font.text_length(t, fontsize=z) for t, z, _ in runs) / 2
                    for label, size, rise in runs:
                        page.insert_text((offset + rise, baseline), label, fontsize=size,
                                         fontname='ArialAxis', fontfile=fonts['normal_normal'], rotate=90)
                        baseline -= axis_font.text_length(label, fontsize=size)
                dest = fitz.Rect(x * 72, (11 - y) * 72 - page.rect.height,
                                 x * 72 + page.rect.width, (11 - y) * 72)
                base[0].show_pdf_page(dest, art, page.number)
            pdf = base.tobytes(garbage=4, deflate=True)
        args.output.write_bytes(pdf)
        with fitz.open(args.output) as document:
            args.output.with_suffix('.svg').write_text(document[0].get_svg_image(text_as_path=False))
            document[0].get_pixmap(dpi=args.dpi).save(args.output.with_suffix('.png'))
