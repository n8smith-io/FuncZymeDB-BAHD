#!/usr/bin/env python3
"""
itol_tree_annotation.py

Usage:
python code/phylo/itol_tree_annotation.py \
  --tree data/phylo/BAHDv8_XYchar/BAHDv8_XYchar.pfam.msa.fa.contree \
  --output-tree data/phylo/iTOL_tree_annotation/BAHDv8_XYchar.itol.tree \
  --json_db data/database/BAHDv8.pfam.og.struct.json \
  --extra-seq-tsv data/phylo/BAHDv8_XYchar/BAHDv8_XYchar.tsv \
  --donor-type-out data/phylo/iTOL_tree_annotation/BAHDv8_XYchar_donor_type.itol.txt \
  --acceptor-superclass-out data/phylo/iTOL_tree_annotation/BAHDv8_XYchar_acceptor_categories.itol.txt \
  --color-choices data/reference/color/color_choices.json \
  --og-range-out data/phylo/iTOL_tree_annotation/BAHDv8_XYchar_og_ranges.itol.txt \
  --og-to-clade data/phylo/iTOL_tree_annotation/BAHDv8_og_to_clade_labels.tsv \
  --clade-label-out data/phylo/iTOL_tree_annotation/BAHDv8_XYchar_clade_labels.itol.txt \
  --clade-no-subclade-range-out data/phylo/iTOL_tree_annotation/BAHDv8_XYchar_clade_only_labels.itol.txt \
  --og-to-clade-out data/phylo/iTOL_tree_annotation/BAHDv8_XYchar_og_clade_map.tsv \
  --og-range-lighten 0.3 \
  --og-report
"""

import argparse
from bisect import bisect_left
import json
import sys
from pathlib import Path
from collections import Counter
import re

from Bio import Phylo


def parse_tree(tree_path):
    return Phylo.read(tree_path, "newick")


def order_display_tips(tree, tip_order):
    """Rotate siblings to follow the reference order as closely as their splits allow."""
    rank = {name: i for i, name in enumerate(tip_order)}
    positions = {}
    for node in tree.find_clades(order="postorder"):
        if node.is_terminal():
            positions[node] = [rank[node.name]] if node.name in rank else []
            continue
        if len(node.clades) == 2:
            left, right = (positions[child] for child in node.clades)
            inversions = sum(bisect_left(right, i) for i in left)
            if 2 * inversions > len(left) * len(right):
                node.clades.reverse()
        else:
            node.clades.sort(key=lambda child: (
                sum(positions[child]) / len(positions[child]) if positions[child] else float("inf")))
        positions[node] = sorted(i for child in node.clades for i in positions[child])


def build_compound_lookup(compounds):
    lookup = {}
    for name, info in compounds.items():
        lookup[name] = info
        for alt in info.get("alternative_names") or []:
            lookup.setdefault(alt, info)
    return lookup


def donor_types_by_enzyme(data):
    compounds = data.get("compounds", {})
    reactions = data.get("reactions", {})
    comp_lookup = build_compound_lookup(compounds)

    enzyme_donors = {}
    for rxn in reactions.values():
        enzyme_id = rxn.get("enzyme_id")
        if not enzyme_id:
            continue
        donors = rxn.get("donors") or []
        enzyme_donors.setdefault(enzyme_id, []).extend(donors)

    enzyme_types = {}
    missing = set()
    for enzyme_id, donors in enzyme_donors.items():
        aliphatic = False
        aromatic = False
        for donor in donors:
            info = comp_lookup.get(donor)
            if not info:
                missing.add(donor)
                continue
            if info.get("aliphatic"):
                aliphatic = True
            if info.get("aromatic"):
                aromatic = True
        if aliphatic or aromatic:
            enzyme_types[enzyme_id] = (aliphatic, aromatic)
    return enzyme_types, missing


def parse_extra_values(raw, delimiter="|"):
    if raw is None:
        return []
    if isinstance(raw, str):
        values = [item.strip() for item in raw.split(delimiter)]
    else:
        values = []
        for item in raw:
            if isinstance(item, str):
                values.append(item.strip())
    cleaned = []
    for item in values:
        if not item or item.upper() in {"NA", "N/A"}:
            continue
        cleaned.append(item)
    return cleaned


def parse_extra_sequences(path):
    entries = []
    with open(path) as handle:
        lines = [line.rstrip("\n") for line in handle if line.strip()]
    if not lines:
        return entries
    header = [col.strip() for col in lines[0].split("\t")]
    if header and header[0].lower() in {"id_in_tree", "id", "sequence_id"}:
        lines = lines[1:]
    for line in lines:
        parts = [col.strip() for col in line.split("\t")]
        if len(parts) < 4:
            continue
        seq_id, og, donor_raw, acceptor_raw = parts[:4]
        donor_types = parse_extra_values(donor_raw)
        acceptor_supers = parse_extra_values(acceptor_raw)
        entries.append(
            {
                "id": seq_id,
                "og": og,
                "donor_types": donor_types,
                "acceptor_superclasses": acceptor_supers,
            }
        )
    return entries


def donor_type_flags(donor_types):
    aliphatic = False
    aromatic = False
    for item in donor_types:
        lowered = item.lower()
        if "both" in lowered:
            aliphatic = True
            aromatic = True
        if "aliphatic" in lowered:
            aliphatic = True
        if "aromatic" in lowered:
            aromatic = True
    return aliphatic, aromatic


def apply_extra_ogs(data, og_updates):
    if not og_updates:
        return
    enzymes = data.setdefault("enzymes", {})
    for seq_id, og in og_updates.items():
        if not og:
            continue
        entry = enzymes.setdefault(seq_id, {})
        orth = entry.setdefault("orthology_data", {})
        orth["orthologous_group"] = og


def acceptor_superclasses_by_enzyme(data, color_choices_path, extra_superclasses=None):
    with open(color_choices_path) as handle:
        color_choices = json.load(handle)
    superclass_colors = (color_choices.get("superclasses") or {})
    pathway_colors = (color_choices.get("pathways") or {})

    compounds = data.get("compounds", {})
    reactions = data.get("reactions", {})

    enzyme_acceptors = {}
    for rxn in reactions.values():
        enzyme_id = rxn.get("enzyme_id")
        if not enzyme_id:
            continue
        acceptors = rxn.get("acceptors") or []
        enzyme_acceptors.setdefault(enzyme_id, []).extend(acceptors)

    superclass_counts = Counter()
    enzyme_superclasses = {}

    def normalize_npclassifier_field(values):
        return parse_extra_values(values, delimiter="|")
    for enzyme_id, acceptors in enzyme_acceptors.items():
        supers = set()
        for acceptor in acceptors:
            info = compounds.get(acceptor)
            if not info:
                continue
            npclassifier = info.get("npclassifier") or {}
            super_candidates = normalize_npclassifier_field(
                npclassifier.get("superclass_results")
            )
            pathway_candidates = normalize_npclassifier_field(
                npclassifier.get("pathway_results")
            )
            if super_candidates:
                supers.update(super_candidates)
            elif pathway_candidates:
                supers.update([f"{name} (p)" for name in pathway_candidates])
            else:
                supers.add("Unclassified")
        if supers:
            enzyme_superclasses[enzyme_id] = supers
            for superclass in supers:
                superclass_counts[superclass] += 1

    if extra_superclasses:
        for enzyme_id, supers in extra_superclasses.items():
            if not supers:
                continue
            current = enzyme_superclasses.setdefault(enzyme_id, set())
            for superclass in supers:
                if superclass not in current:
                    superclass_counts[superclass] += 1
                current.add(superclass)

    top = [name for name, _ in superclass_counts.most_common()]
    colors = []
    for name in top:
        if name.endswith(" (p)"):
            base = name[:-4]
            entry = pathway_colors.get(base) or {}
        else:
            entry = superclass_colors.get(name) or {}
        colors.append(entry.get("hex") or "#636363")
    merged_label = "Other (single compound)"
    merged_color = "#bdbdbd"
    unclassified_color = "#636363"

    orig_top = list(top)
    orig_colors = list(colors)

    merged_indices = [idx for idx, color in enumerate(orig_colors) if color.lower() == merged_color]
    unclassified_indices = [
        idx
        for idx, name in enumerate(orig_top)
        if name.strip().lower().startswith("unclassified")
    ]
    if merged_indices:
        merged_set = {orig_top[idx] for idx in merged_indices}
        for enzyme_id, supers in enzyme_superclasses.items():
            if supers.intersection(merged_set):
                supers.difference_update(merged_set)
                supers.add(merged_label)

    base_names = [
        name
        for idx, name in enumerate(orig_top)
        if idx not in merged_indices and idx not in unclassified_indices
    ]
    base_colors = [
        color
        for idx, color in enumerate(orig_colors)
        if idx not in merged_indices and idx not in unclassified_indices
    ]

    top = list(base_names)
    colors = list(base_colors)

    if merged_indices:
        top.append(merged_label)
        colors.append(merged_color)

    if unclassified_indices:
        unclassified_names = [orig_top[idx] for idx in unclassified_indices]
        top.extend(unclassified_names)
        colors.extend([unclassified_color] * len(unclassified_names))
    return top, colors, enzyme_superclasses




CLADE_LABEL_RE = re.compile(r"^Clade_(\d+)$")


def is_clade_label(label):
    return bool(label) and CLADE_LABEL_RE.match(label) is not None


def format_clade_label(label):
    match = CLADE_LABEL_RE.match(label or "")
    if not match:
        return label
    return f"C:{match.group(1)}"


def clade_label_sort_key(label):
    if not label:
        return (1, "")
    match = CLADE_LABEL_RE.match(label)
    if match:
        return (0, int(match.group(1)))
    return (1, label)


def parse_og_to_clade(path):
    clade_to_ogs = {}
    subclade_to_ogs = {}
    for line in Path(path).read_text().splitlines():
        if not line.strip():
            continue
        parts = line.rstrip("\n").split("\t")
        if len(parts) < 1:
            continue
        og_core = parts[0].strip()
        suffix = parts[1].strip() if len(parts) > 1 else ""
        clade_field = parts[2].strip() if len(parts) > 2 else ""

        clade_labels = [label.strip() for label in clade_field.split(",") if label.strip()]
        for clade_label in clade_labels:
            if is_clade_label(clade_label):
                clade_to_ogs.setdefault(clade_label, set()).add(og_core)

        if suffix:
            if is_clade_label(suffix):
                clade_to_ogs.setdefault(suffix, set()).add(og_core)
            else:
                subclade_to_ogs.setdefault(suffix, set()).add(og_core)

    return clade_to_ogs, subclade_to_ogs


def invert_og_clade_mapping(clade_to_ogs, subclade_to_ogs):
    def clade_id(label):
        if label.startswith("Clade_"):
            return label.split("_", 1)[1]
        if label.startswith("C:"):
            return label.split(":", 1)[1]
        return label

    og_to_clades = {}
    og_to_subclades = {}
    for clade_label, ogs in clade_to_ogs.items():
        for og in ogs:
            og_to_clades.setdefault(og, set()).add(clade_id(clade_label))
    for subclade_label, ogs in subclade_to_ogs.items():
        for og in ogs:
            og_to_subclades.setdefault(og, set()).add(subclade_label)
    return og_to_clades, og_to_subclades


def build_clade_label_nodes(tree, og_lcas, og_to_clade_path, clade_tips=()):
    clade_to_ogs, subclade_to_ogs = parse_og_to_clade(og_to_clade_path)
    og_to_node = {item["og"]: item["ancestor"] for item in og_lcas}
    clade_nodes = {}
    subclade_nodes = {}

    for clade_label in sorted(clade_to_ogs.keys(), key=clade_label_sort_key):
        ogs = [og for og in clade_to_ogs[clade_label] if og in og_to_node]
        if not ogs:
            continue
        nodes = [og_to_node[og] for og in ogs]
        ancestor = nodes[0] if len(nodes) == 1 else tree.common_ancestor(*nodes)
        clade_nodes[clade_label] = ancestor

    tips = {tip.name: tip for tip in tree.get_terminals()}
    for label, tip in clade_tips:
        if label not in clade_nodes or tip not in tips:
            raise ValueError(f"Unknown clade or tree tip in clade inclusion: {label}, {tip}")
        clade_nodes[label] = tree.common_ancestor(clade_nodes[label], tips[tip])

    for subclade_label in sorted(subclade_to_ogs.keys()):
        ogs = [og for og in subclade_to_ogs[subclade_label] if og in og_to_node]
        if not ogs:
            continue
        nodes = [og_to_node[og] for og in ogs]
        ancestor = nodes[0] if len(nodes) == 1 else tree.common_ancestor(*nodes)
        subclade_nodes[subclade_label] = ancestor

    return clade_nodes, subclade_nodes


def write_itol_binary(leaves, enzyme_types, output_path):
    lines = [
        "DATASET_BINARY",
        "SEPARATOR COMMA",
        "DATASET_LABEL,donor_type",
        "COLOR,#000000",
        "FIELD_LABELS,aliphatic,aromatic",
        "FIELD_COLORS,#000000,#000000",
        "FIELD_SHAPES,2,2",
        "SHOW_INTERNAL,0",
        "SYMBOL_SPACING,10",
        "DATA",
    ]
    for leaf in leaves:
        aliphatic, aromatic = enzyme_types.get(leaf, (False, False))
        aliphatic_val = 1 if aliphatic else -1
        aromatic_val = 0 if aromatic else -1
        lines.append(f"{leaf},{aliphatic_val},{aromatic_val}")
    Path(output_path).write_text("\n".join(lines) + "\n")


def write_itol_acceptor_superclass_binary(leaves, superclasses, colors, enzyme_superclasses, output_path):
    shapes = ",".join(["2"] * len(superclasses))
    labels = ",".join(superclasses)
    color_line = ",".join(colors)
    lines = [
        "DATASET_BINARY",
        "SEPARATOR COMMA",
        "DATASET_LABEL,acceptor_superclasses",
        "COLOR,#000000",
        f"FIELD_LABELS,{labels}",
        f"FIELD_COLORS,{color_line}",
        f"FIELD_SHAPES,{shapes}",
        "SHOW_INTERNAL,0",
        "SYMBOL_SPACING,10",
        "DATA",
    ]
    for leaf in leaves:
        present = enzyme_superclasses.get(leaf, set())
        vals = []
        for sc in superclasses:
            vals.append("1" if sc in present else "-1")
        lines.append(f"{leaf}," + ",".join(vals))
    Path(output_path).write_text("\n".join(lines) + "\n")


def node_id_for_clade(clade):
    if clade is None:
        return None
    if clade.is_terminal():
        return clade.name

    children = [child for child in clade.clades if child.get_terminals()]
    if len(children) >= 2:
        leaf1 = next((t.name for t in children[0].get_terminals() if t.name), None)
        leaf2 = None
        for child in children[1:]:
            leaf2 = next((t.name for t in child.get_terminals() if t.name), None)
            if leaf2:
                break
        if leaf1 and leaf2:
            return f"{leaf1}|{leaf2}"

    terminals = [term.name for term in clade.get_terminals() if term.name]
    if len(terminals) >= 2:
        return f"{terminals[0]}|{terminals[1]}"
    if len(terminals) == 1:
        return terminals[0]
    return None


def format_range_line(
    node_id,
    fill,
    label,
    gradient="",
    line_color="",
    line_style="",
    line_width="",
    label_color="#000000",
    label_size="1",
    label_style="normal",
):
    fields = [
        node_id,
        node_id,
        fill,
        gradient,
        line_color,
        line_style,
        line_width,
        label,
        label_color,
        label_size,
        label_style,
    ]
    return "\t".join(fields)


def write_itol_ranges_for_labels(label_ranges, output_path, dataset_label):
    lines = [
        "DATASET_RANGE",
        "SEPARATOR TAB",
        f"DATASET_LABEL\t{dataset_label}",
        "COLOR\t#cccccc",
        "RANGE_TYPE\tbox",
        "RANGE_COVER\tclade",
        "UNROOTED_SMOOTH\tsimplify",
        "COVER_LABELS\t0",
        "SHOW_LABELS\t0",
        "DATA",
    ]
    for item in label_ranges:
        node_id = item["node_id"]
        fill = item["color"]
        label = item.get("label") or ""
        lines.append(format_range_line(node_id, fill, label))
    Path(output_path).write_text("\n".join(lines) + "\n")


def write_itol_outline_ranges_for_labels(label_ranges, output_path, dataset_label, fill_color):
    lines = [
        "DATASET_RANGE",
        "SEPARATOR TAB",
        f"DATASET_LABEL\t{dataset_label}",
        "COLOR\t#cccccc",
        "RANGE_TYPE\tbox",
        "RANGE_COVER\tclade",
        "UNROOTED_SMOOTH\tsimplify",
        "COVER_LABELS\t0",
        "SHOW_LABELS\t0",
        "DATA",
    ]
    for item in label_ranges:
        node_id = item["node_id"]
        label = item.get("label") or ""
        lines.append(
            format_range_line(
                node_id,
                fill_color,
                label,
                line_color="#000000",
                line_style="solid",
                line_width="1",
            )
        )
    Path(output_path).write_text("\n".join(lines) + "\n")


def preserve_bootstrap_comments(tree):
    def parse_comment_value(value):
        try:
            parsed = float(value)
        except (TypeError, ValueError):
            return None
        return int(parsed) if parsed.is_integer() else parsed

    for clade in tree.get_nonterminals():
        if clade.comment is None and clade.confidence is None:
            continue
        if clade.comment is None and clade.confidence is not None:
            value = clade.confidence
            if isinstance(value, float) and value.is_integer():
                value = int(value)
            clade.comment = str(value)
        if clade.confidence is None and clade.comment is not None:
            parsed = parse_comment_value(clade.comment)
            if parsed is not None:
                clade.confidence = parsed


def collect_og_lcas(tree, data):
    leaf_names = {term.name for term in tree.get_terminals() if term.name}
    og_to_leaves = {}
    for enzyme_id, info in data.get("enzymes", {}).items():
        if enzyme_id not in leaf_names:
            continue
        og = (info.get("orthology_data") or {}).get("orthologous_group")
        if not og or og == "NA":
            continue
        og_to_leaves.setdefault(og, []).append(enzyme_id)

    og_lcas = []
    for og, leaves in og_to_leaves.items():
        if len(leaves) < 2:
            continue
        clades = [tree.find_any(name=leaf) for leaf in leaves]
        clades = [clade for clade in clades if clade is not None]
        if len(clades) < 2:
            continue
        ancestor = tree.common_ancestor(*clades)
        if ancestor.is_terminal():
            continue
        terminals = [term.name for term in ancestor.get_terminals() if term.name]
        og_lcas.append({"og": og, "ancestor": ancestor, "terminals": terminals})
    return og_lcas


def collect_single_og_leaves(tree, data):
    leaf_names = {term.name for term in tree.get_terminals() if term.name}
    og_to_leaves = {}
    for enzyme_id, info in data.get("enzymes", {}).items():
        if enzyme_id not in leaf_names:
            continue
        og = (info.get("orthology_data") or {}).get("orthologous_group")
        if not og or og == "NA":
            continue
        og_to_leaves.setdefault(og, []).append(enzyme_id)

    singles = {}
    for og, leaves in og_to_leaves.items():
        if len(leaves) == 1:
            singles[og] = leaves[0]
    return singles


def group_og_lcas_by_ancestor(og_lcas):
    groups = {}
    for item in og_lcas:
        ancestor = item["ancestor"]
        groups.setdefault(ancestor, []).append(item)
    return groups


def build_og_hierarchy(tree, og_lcas):
    parent_map = {}
    for clade in tree.get_nonterminals():
        for child in clade.clades:
            parent_map[child] = clade

    groups = group_og_lcas_by_ancestor(og_lcas)
    og_children = {ancestor: [] for ancestor in groups}
    og_parent_map = {}
    for ancestor in groups:
        current = parent_map.get(ancestor)
        og_parent = None
        while current is not None:
            if current in groups:
                og_parent = current
                break
            current = parent_map.get(current)
        og_parent_map[ancestor] = og_parent
        if og_parent is not None:
            og_children[og_parent].append(ancestor)

    def desc_depth(ancestor):
        children = og_children.get(ancestor, [])
        if not children:
            return 0
        return 1 + max(desc_depth(child) for child in children)

    max_depth = 0
    for ancestor, items in groups.items():
        depth = desc_depth(ancestor)
        max_depth = max(max_depth, depth)
        level = 0
        current = og_parent_map.get(ancestor)
        while current is not None:
            level += 1
            current = og_parent_map.get(current)
        for item in items:
            item["og_parent"] = og_parent_map.get(ancestor)
            item["og_desc_depth"] = depth
            item["og_children"] = og_children.get(ancestor, [])
            item["og_level"] = level
    return max_depth


def format_og_label(ogs):
    def og_number_text(og):
        match = re.match(r"^OG0*(\d+)$", og)
        if not match:
            return og
        number = match.group(1)
        return number if number else "0"

    def og_sort_key(og):
        cleaned = og_number_text(og)
        return int(cleaned) if cleaned.isdigit() else cleaned

    parts = []
    for og in sorted(ogs, key=og_sort_key):
        cleaned = og_number_text(og)
        parts.append(cleaned)
    return "OG:" + "/".join(parts)


def compute_og_spans(tree, og_lcas):
    leaf_order = [term.name for term in tree.get_terminals() if term.name]
    leaf_index = {name: idx for idx, name in enumerate(leaf_order)}
    for item in og_lcas:
        og_terminals = [name for name in item["terminals"] if name in leaf_index]
        if len(og_terminals) < 2:
            item["start_idx"] = None
            item["end_idx"] = None
            continue
        ordered = sorted(og_terminals, key=lambda name: leaf_index[name])
        item["start_idx"] = leaf_index[ordered[0]]
        item["end_idx"] = leaf_index[ordered[-1]]
    return leaf_order, leaf_index


def assign_colors_by_hierarchy(tree, og_lcas, palette_size):
    if palette_size <= 0:
        return
    compute_og_spans(tree, og_lcas)
    for item in og_lcas:
        item.pop("color_index", None)

    groups = group_og_lcas_by_ancestor(og_lcas)
    if not groups:
        return
    parent_map = {}
    for clade in tree.get_nonterminals():
        for child in clade.clades:
            parent_map[child] = clade

    og_by_ancestor = {}
    for ancestor, items in groups.items():
        starts = [item.get("start_idx") for item in items if item.get("start_idx") is not None]
        ends = [item.get("end_idx") for item in items if item.get("end_idx") is not None]
        depths = [item.get("og_desc_depth", 0) for item in items]
        levels = [item.get("og_level", 0) for item in items]
        og_by_ancestor[ancestor] = {
            "ancestor": ancestor,
            "start_idx": min(starts) if starts else None,
            "end_idx": max(ends) if ends else None,
            "og_desc_depth": max(depths) if depths else 0,
            "og_level": max(levels) if levels else 0,
        }

    og_children = {ancestor: [] for ancestor in og_by_ancestor}
    for ancestor in og_by_ancestor:
        current = parent_map.get(ancestor)
        og_parent = None
        while current is not None:
            if current in og_by_ancestor:
                og_parent = current
                break
            current = parent_map.get(current)
        og_by_ancestor[ancestor]["og_parent"] = og_parent
        if og_parent is not None:
            og_children[og_parent].append(ancestor)
    for ancestor, item in og_by_ancestor.items():
        item["og_children"] = [og_by_ancestor[child] for child in og_children.get(ancestor, [])]

    palette = list(range(palette_size)) if palette_size > 0 else [0]
    darkest = palette[0]
    second_darkest = palette[1] if len(palette) > 1 else darkest
    third_darkest = palette[2] if len(palette) > 2 else second_darkest
    fourth_darkest = palette[3] if len(palette) > 3 else third_darkest
    lightest = palette[-1]

    og_nodes = list(og_by_ancestor.values())

    def has_grandchildren(item):
        return item.get("og_desc_depth", 0) >= 2

    def is_child_of_grandparent(item):
        parent = item.get("og_parent")
        if parent is None:
            return False
        parent_item = og_by_ancestor.get(parent)
        return parent_item is not None and has_grandchildren(parent_item)

    def is_grandchild_of_grandparent(item):
        parent = item.get("og_parent")
        if parent is None:
            return False
        grandparent = og_by_ancestor.get(parent, {}).get("og_parent")
        if grandparent is None:
            return False
        grandparent_item = og_by_ancestor.get(grandparent)
        return grandparent_item is not None and has_grandchildren(grandparent_item)

    # 1) Grandparent OGs (with grandchildren) -> darkest.
    for item in og_nodes:
        if has_grandchildren(item):
            item["color_index"] = darkest

    # 2) Children of grandparent OGs -> alternate 2nd/3rd darkest.
    sibling_groups = {}
    for item in og_nodes:
        if item.get("color_index") is None and is_child_of_grandparent(item):
            sibling_groups.setdefault(item.get("og_parent"), []).append(item)
    for siblings in sibling_groups.values():
        ordered = sorted(siblings, key=lambda entry: entry.get("start_idx", 0))
        alt = [second_darkest, third_darkest] if second_darkest != third_darkest else [second_darkest]
        for idx, child in enumerate(ordered):
            child["color_index"] = alt[idx % len(alt)]

    # 3) Grandchildren of grandparent OGs -> fourth darkest.
    for item in og_nodes:
        if item.get("color_index") is None and is_grandchild_of_grandparent(item):
            item["color_index"] = fourth_darkest

    # 4) Parents with children but no grandchildren -> second darkest.
    for item in og_nodes:
        if (
            item.get("color_index") is None
            and item.get("og_desc_depth", 0) == 1
            and not has_grandchildren(item)
        ):
            item["color_index"] = second_darkest

    # 5) Children of those parents -> 4th darkest, with adjacency fallback to 3rd for larger OGs.
    sibling_groups = {}
    for item in og_nodes:
        if item.get("color_index") is None and item.get("og_parent") is not None:
            parent_item = og_by_ancestor.get(item.get("og_parent"))
            if parent_item and parent_item.get("color_index") == second_darkest:
                sibling_groups.setdefault(item.get("og_parent"), []).append(item)
    for siblings in sibling_groups.values():
        ordered = sorted(siblings, key=lambda entry: entry.get("start_idx", 0))
        for child in ordered:
            child["color_index"] = fourth_darkest
        for idx in range(1, len(ordered)):
            prev_child = ordered[idx - 1]
            child = ordered[idx]
            if prev_child.get("end_idx") is None or child.get("start_idx") is None:
                continue
            if prev_child["end_idx"] + 1 != child["start_idx"]:
                continue
            if prev_child.get("color_index") != fourth_darkest or child.get("color_index") != fourth_darkest:
                continue
            prev_span = (prev_child.get("end_idx") or 0) - (prev_child.get("start_idx") or 0)
            span = (child.get("end_idx") or 0) - (child.get("start_idx") or 0)
            if span >= prev_span:
                child["color_index"] = third_darkest
            else:
                prev_child["color_index"] = third_darkest

    # 6) Leaf OGs with grandparents but no assigned color -> lightest.
    for item in og_nodes:
        if item.get("color_index") is None and item.get("og_level", 0) >= 2:
            item["color_index"] = lightest

    # 7) Remaining OGs (no parent/child relationships) -> alternate 2nd/3rd darkest.
    ordered = sorted(og_nodes, key=lambda entry: entry.get("start_idx", 0))
    last_color = None
    for item in ordered:
        if item.get("color_index") is not None:
            last_color = item["color_index"]
            continue
        if item.get("og_parent") is not None or item.get("og_children"):
            continue
        alt = [second_darkest, third_darkest] if second_darkest != third_darkest else [second_darkest]
        if last_color is None:
            item["color_index"] = alt[0]
        else:
            item["color_index"] = alt[1] if len(alt) > 1 and last_color == alt[0] else alt[0]
        last_color = item["color_index"]

    # 8) Final fallback.
    for item in og_nodes:
        if item.get("color_index") is None:
            item["color_index"] = second_darkest

    # TEMP EDGE CASE: force OG0000288 to third-darkest to avoid a known adjacency clash.
    for item in og_lcas:
        if item.get("og") == "OG0000288":
            item["color_index"] = third_darkest

    for item in og_lcas:
        ancestor = item["ancestor"]
        color_index = og_by_ancestor.get(ancestor, {}).get("color_index", 0)
        item["color_index"] = color_index


def report_og_colors(og_lcas, og_ranges, colors):
    range_by_og = {}
    for item in og_ranges:
        for og in item.get("ogs", []):
            range_by_og[og] = item
    groups = group_og_lcas_by_ancestor(og_lcas)
    ogs_by_ancestor = {ancestor: [item["og"] for item in items] for ancestor, items in groups.items()}
    children_map = {}
    for ancestor, items in groups.items():
        parent = items[0].get("og_parent") if items else None
        if parent is not None:
            children_map.setdefault(parent, []).append(ancestor)

    for item in sorted(og_lcas, key=lambda entry: entry["og"]):
        og = item["og"]
        range_item = range_by_og.get(og)
        color_index = range_item.get("color_index") if range_item else None
        color = colors[color_index] if color_index is not None else "NA"
        node_label = range_item.get("label") if range_item else "NA"
        parent_ancestor = item.get("og_parent")
        parent_og = "NA"
        if parent_ancestor in ogs_by_ancestor:
            parent_og = ",".join(sorted(ogs_by_ancestor[parent_ancestor]))
        child_ogs = []
        for child_ancestor in children_map.get(item["ancestor"], []):
            child_ogs.extend(ogs_by_ancestor.get(child_ancestor, []))
        child_text = ",".join(sorted(child_ogs)) if child_ogs else "NA"
        depth = item.get("og_desc_depth", 0)
        print(f"{og}\tcolor={color}\tdepth={depth}\tparent={parent_og}\tchildren={child_text}\tlabel={node_label}")


def og_ranges_by_lca(tree, og_lcas):
    compute_og_spans(tree, og_lcas)
    ranges_by_node = {}
    for item in og_lcas:
        ancestor = item["ancestor"]
        node_id = node_id_for_clade(ancestor)
        if not node_id:
            continue
        start = item.get("start_idx")
        end = item.get("end_idx")
        if start is None or end is None or start == end:
            continue
        entry = ranges_by_node.setdefault(
            ancestor,
            {
                "node_id": node_id,
                "start_idx": start,
                "end_idx": end,
                "og_desc_depth": item.get("og_desc_depth", 0),
                "color_index": item.get("color_index", 0),
                "ogs": [],
            },
        )
        entry["ogs"].append(item["og"])
        entry["start_idx"] = min(entry["start_idx"], start)
        entry["end_idx"] = max(entry["end_idx"], end)
        entry["og_desc_depth"] = max(entry["og_desc_depth"], item.get("og_desc_depth", 0))
        entry["color_index"] = min(entry["color_index"], item.get("color_index", 0))
    ranges = []
    for entry in ranges_by_node.values():
        entry["label"] = format_og_label(entry["ogs"])
        ranges.append(entry)
    return ranges


def build_clade_label_annotations(tree, og_lcas, clade_nodes, subclade_nodes):
    label_ranges = []
    leaf_order, leaf_index = compute_og_spans(tree, og_lcas)
    del leaf_order

    for clade_label in sorted(clade_nodes.keys(), key=clade_label_sort_key):
        ancestor = clade_nodes[clade_label]
        node_id = node_id_for_clade(ancestor)
        if not node_id:
            continue
        terminals = [t.name for t in ancestor.get_terminals() if t.name in leaf_index]
        if not terminals:
            continue
        start = min(leaf_index[name] for name in terminals)
        end = max(leaf_index[name] for name in terminals)
        label_ranges.append(
            {
                "node_id": node_id,
                "start_idx": start,
                "end_idx": end,
                "label": format_clade_label(clade_label),
                "raw_label": clade_label,
                "kind": "clade",
            }
        )

    for subclade_label in sorted(subclade_nodes.keys()):
        ancestor = subclade_nodes[subclade_label]
        node_id = node_id_for_clade(ancestor)
        if not node_id:
            continue
        terminals = [t.name for t in ancestor.get_terminals() if t.name in leaf_index]
        if not terminals:
            continue
        start = min(leaf_index[name] for name in terminals)
        end = max(leaf_index[name] for name in terminals)
        label_ranges.append(
            {
                "node_id": node_id,
                "start_idx": start,
                "end_idx": end,
                "label": f"sc:{subclade_label}",
                "kind": "subclade",
            }
        )

    return label_ranges


def build_sequence_og_clade_rows(tree, data, clade_nodes):
    leaf_names = {term.name for term in tree.get_terminals() if term.name}
    clade_leaf_sets = {
        label: {term.name for term in clade.get_terminals() if term.name}
        for label, clade in clade_nodes.items()
    }
    rows = []
    for enzyme_id, info in data.get("enzymes", {}).items():
        if enzyme_id not in leaf_names:
            continue
        og = (info.get("orthology_data") or {}).get("orthologous_group")
        if not og:
            og = "NA"
        labels = [label for label, leaves in clade_leaf_sets.items() if enzyme_id in leaves]
        label_text = ",".join(sorted(labels, key=clade_label_sort_key)) if labels else "NA"
        rows.append((enzyme_id, og, label_text))
    rows.sort(key=lambda row: row[0])
    return rows


def write_sequence_og_clade_tsv(rows, output_path):
    lines = ["\t".join(row) for row in rows]
    Path(output_path).write_text("\n".join(lines) + "\n")


def clades_without_subclades(clade_nodes, subclade_nodes):
    clade_terminals = {
        label: {term.name for term in clade.get_terminals() if term.name}
        for label, clade in clade_nodes.items()
    }
    subclade_terminals = [
        {term.name for term in clade.get_terminals() if term.name}
        for clade in subclade_nodes.values()
    ]
    clades_no_sub = []
    for clade_label, terminals in clade_terminals.items():
        if not terminals:
            continue
        has_sub = False
        for sub_terms in subclade_terminals:
            if sub_terms and sub_terms.issubset(terminals):
                has_sub = True
                break
        if not has_sub:
            clades_no_sub.append(clade_label)
    return clades_no_sub



def compute_conflict_count(leaf_count, og_ranges):
    end_map = {}
    start_map = {}
    for item in og_ranges:
        start = item["start_idx"]
        end = item["end_idx"]
        length = end - start
        item["length"] = length
        end_map.setdefault(end, []).append(item)
        start_map.setdefault(start, []).append(item)

    conflicts = 0
    for boundary in range(leaf_count - 1):
        left_candidates = end_map.get(boundary, [])
        right_candidates = start_map.get(boundary + 1, [])
        if not left_candidates or not right_candidates:
            continue
        left = min(left_candidates, key=lambda item: item["length"])
        right = min(right_candidates, key=lambda item: item["length"])
        if left.get("color_index") == right.get("color_index"):
            conflicts += 1
    return conflicts


def rotate_tree_with_ete(
    tree,
    data,
    output_path,
    color_choices_path,
    og_to_clade_path,
    extra_superclasses=None,
):
    try:
        from ete3 import Tree as EteTree
    except ImportError:
        print("Warning: ete3 is not installed; skipping rotation.", file=sys.stderr)
        return False

    superclasses, _, enzyme_superclasses = acceptor_superclasses_by_enzyme(
        data,
        color_choices_path,
        extra_superclasses,
    )
    superclass_filter = set(superclasses)
    og_to_clades = {}
    og_to_subclades = {}
    if og_to_clade_path:
        clade_to_ogs, subclade_to_ogs = parse_og_to_clade(og_to_clade_path)
        og_to_clades, og_to_subclades = invert_og_clade_mapping(clade_to_ogs, subclade_to_ogs)
    else:
        print("Warning: --og-to-clade not provided; rotation will use OG only.", file=sys.stderr)

    leaf_lineage = {}
    leaf_sc_sets = {}
    for enzyme_id, supers in enzyme_superclasses.items():
        sc_set = set(supers)
        if superclass_filter:
            sc_set = sc_set.intersection(superclass_filter)
        leaf_sc_sets[enzyme_id] = sc_set
        og = (data.get("enzymes", {}).get(enzyme_id, {}).get("orthology_data") or {}).get(
            "orthologous_group",
            "NA",
        )
        clades = sorted(og_to_clades.get(og, []))
        subclades = sorted(og_to_subclades.get(og, []))
        clade_part = ",".join(clades) if clades else "NA"
        subclade_part = ",".join(subclades) if subclades else "NA"
        leaf_lineage[enzyme_id] = f"C:{clade_part}|sc:{subclade_part}|OG:{og}"

    from io import StringIO

    handle = StringIO()
    Phylo.write(tree, handle, "newick")
    newick_text = re.sub(r"\[[^\]]*\]", "", handle.getvalue())
    newick_text = newick_text.replace("OG:", "OG__COLON__")
    ete_tree = EteTree(newick_text, format=0)

    for node in ete_tree.traverse("postorder"):
        if node.is_leaf():
            node.sc_counter = Counter(leaf_sc_sets.get(node.name, set()))
            node.lineage_sig = leaf_lineage.get(node.name)
        else:
            child_lineages = [child.lineage_sig for child in node.children]
            if (
                child_lineages
                and all(sig == child_lineages[0] and sig is not None for sig in child_lineages)
            ):
                node.lineage_sig = child_lineages[0]
            else:
                node.lineage_sig = None
            counter = Counter()
            for child in node.children:
                counter.update(getattr(child, "sc_counter", Counter()))
            node.sc_counter = counter

    rotations = 0
    for node in ete_tree.traverse("postorder"):
        if node.is_leaf() or len(node.children) < 2:
            continue
        child_lineages = [child.lineage_sig for child in node.children]
        if not child_lineages or any(sig is None for sig in child_lineages):
            continue
        if any(sig != child_lineages[0] for sig in child_lineages):
            continue

        def child_key(child):
            sc_set = sorted(child.sc_counter)
            return (sc_set, -len(sc_set))

        ordered = sorted(node.children, key=child_key)
        if ordered != node.children:
            if len(node.children) == 2:
                node.swap_children()
            else:
                node.children = ordered
            rotations += 1

    output_newick = ete_tree.write(format=0)
    output_newick = output_newick.replace("OG__COLON__", "OG:")
    with open(output_path, "w") as handle:
        handle.write(output_newick)
    print(f"Applied {rotations} clade rotations.")
    return True


def normalize_colors(colors, alpha, lighten):
    def hex_to_rgb(hex_color):
        value = hex_color.lstrip("#")
        if len(value) != 6:
            raise ValueError(f"Expected 6-digit hex color, got: {hex_color}")
        red = int(value[0:2], 16)
        green = int(value[2:4], 16)
        blue = int(value[4:6], 16)
        return red, green, blue

    def lighten_rgb(red, green, blue, factor):
        factor = max(0.0, min(1.0, factor))
        red = int(round(red + (255 - red) * factor))
        green = int(round(green + (255 - green) * factor))
        blue = int(round(blue + (255 - blue) * factor))
        return red, green, blue

    normalized = []
    for color in colors:
        color = color.strip()
        if not color:
            continue
        if color.startswith("#"):
            red, green, blue = hex_to_rgb(color)
            if lighten != 0.0:
                red, green, blue = lighten_rgb(red, green, blue, lighten)
            if alpha >= 1.0:
                normalized.append(f"rgb({red},{green},{blue})")
            else:
                normalized.append(f"rgba({red},{green},{blue},{alpha})")
        else:
            normalized.append(color)
    return normalized


def assign_clade_range_colors(label_ranges, colors):
    if not colors:
        for item in label_ranges:
            item["color"] = "#cccccc"
        return

    if len(colors) >= 4:
        clade_palette = [colors[0], colors[1]]
        subclade_palette = [colors[-2], colors[-1]]
    elif len(colors) == 3:
        clade_palette = [colors[0], colors[1]]
        subclade_palette = [colors[2], colors[2]]
    elif len(colors) == 2:
        clade_palette = [colors[0], colors[1]]
        subclade_palette = [colors[0], colors[1]]
    else:
        clade_palette = [colors[0], colors[0]]
        subclade_palette = [colors[0], colors[0]]

    clade_idx = 0
    subclade_idx = 0
    for item in sorted(label_ranges, key=lambda entry: entry.get("start_idx", 0)):
        if item.get("kind") == "subclade":
            item["color"] = subclade_palette[subclade_idx % len(subclade_palette)]
            subclade_idx += 1
        else:
            item["color"] = clade_palette[clade_idx % len(clade_palette)]
            clade_idx += 1


def write_itol_ranges(og_ranges, output_path, colors):
    lines = [
        "DATASET_RANGE",
        "SEPARATOR TAB",
        "DATASET_LABEL\tog_ranges",
        "COLOR\t#cccccc",
        "RANGE_TYPE\tbox",
        "RANGE_COVER\tclade",
        "UNROOTED_SMOOTH\tsimplify",
        "COVER_LABELS\t0",
        "SHOW_LABELS\t0",
        "DATA",
    ]
    for item in og_ranges:
        node_id = item["node_id"]
        fill = item.get("color")
        if not fill:
            color_index = item["color_index"]
            fill = colors[color_index % len(colors)]
        label = item.get("label") or ""
        line = f"{node_id}\t{node_id}\t{fill}\t\t\t\t\t{label}\t#000000\t1\tnormal"
        lines.append(line)
    Path(output_path).write_text("\n".join(lines) + "\n")


def separate_adjacent_og_colors(tree, og_ranges, colors):
    """Recolor touching sectors using the existing palette and preferred colors."""
    tips = {tip.name: tip for tip in tree.get_terminals()}
    ranges_by_node = {}
    for item in og_ranges:
        names = item["node_id"].split("|")
        node = tree.common_ancestor(*(tips[name] for name in names))
        ranges_by_node[node] = item

    neighbors = {node: set() for node in ranges_by_node if not node.is_terminal()}
    height = {}
    for node in tree.find_clades(order="postorder"):
        height[node] = 1 + max((height[child] for child in node.clades), default=-1)
    layers_by_node = {tree.root: ()}
    leaf_layers = []

    def connect(left, right):
        if left is not None and right is not None and left is not right:
            neighbors[left].add(right)
            neighbors[right].add(left)

    for node in tree.find_clades(order="preorder"):
        layers = layers_by_node[node]
        if node in neighbors:
            if layers:
                connect(node, layers[-1])
            layers += (node,)
        if node.is_terminal():
            # White singleton sectors cover everything outward from the tip radius.
            if node in ranges_by_node:
                layers += (node,)
            leaf_layers.append({height[layer]: layer if layer in neighbors else None
                                for layer in layers})
        layers_by_node.update(dict.fromkeys(node.clades, layers))

    for left, right in zip(leaf_layers, leaf_layers[1:]):
        if left == right:
            continue
        left_sector = right_sector = None
        for level in sorted(left.keys() | right.keys(), reverse=True):
            left_sector = left.get(level, left_sector)
            right_sector = right.get(level, right_sector)
            connect(left_sector, right_sector)

    preferred = {node: ranges_by_node[node]["color_index"] for node in neighbors}
    index = {node: i for i, node in enumerate(neighbors)}
    assigned = {}

    def assign():
        if len(assigned) == len(neighbors):
            return True
        blocked = {node: {assigned[n] for n in adjacent if n in assigned}
                   for node, adjacent in neighbors.items() if node not in assigned}
        node = max(blocked, key=lambda n: (len(blocked[n]), len(neighbors[n]), -index[n]))
        candidates = sorted(set(range(len(colors))) - blocked[node],
                            key=lambda color: (color != preferred[node], color))
        for color in candidates:
            assigned[node] = color
            if assign():
                return True
            del assigned[node]
        return False

    if not assign():
        raise ValueError("The existing OG palette cannot separate all touching sectors")
    for node, color in assigned.items():
        ranges_by_node[node]["color_index"] = color
        ranges_by_node[node]["color"] = colors[color]


def main():
    parser = argparse.ArgumentParser(
        description=(
            "Generate an iTOL DATASET_BINARY file marking aliphatic (filled black) "
            "and aromatic (empty black outline) donor substrates per enzyme."
        )
    )
    parser.add_argument("--tree", required=True, help="Newick tree file with enzyme IDs as leaf labels")
    parser.add_argument("--json_db", required=True, help="data/database/BAHDv8.pfam.og.struct.json database file")
    parser.add_argument(
        "--extra-seq-tsv",
        action="append",
        help=(
            "Optional TSV with columns: id_in_tree, OG, donor_type, acceptor_superclass. "
            "Multiple donor/superclass values may be separated with '|'."
        ),
    )
    parser.add_argument(
        "--donor-type-out",
        default="itol_donor_type.txt",
        help="Output iTOL annotation file path",
    )
    parser.add_argument(
        "--output-tree",
        help="Optional path to write a Newick tree with OG labels on LCA nodes",
    )
    parser.add_argument(
        "--og-range-out",
        help="Optional path to write an iTOL DATASET_RANGE file for OG clades",
    )
    parser.add_argument(
        "--single-seq-og-no-white-range",
        action="store_true",
        help="Disable white ranges for OGs represented by a single leaf.",
    )
    parser.add_argument(
        "--og-to-clade",
        help="Path to OG-to-clade TSV (OG core, suffix, clade labels).",
    )
    parser.add_argument(
        "--clade-label-out",
        default="itol_clade_labels.txt",
        help="Output iTOL DATASET_TEXT file for clade/subclade labels.",
    )
    parser.add_argument(
        "--clade-no-subclade-range-out",
        help=(
            "Optional path to write an iTOL DATASET_RANGE file with clade-level labels "
            "(subclades ignored)."
        ),
    )
    parser.add_argument(
        "--og-to-clade-out",
        dest="og_to_clade_out",
        help="Optional path to write a TSV of sequence ID, orthologous group, and clade label.",
    )
    parser.add_argument(
        "--og-clade-seq-out",
        dest="og_to_clade_out",
        help="Deprecated alias for --og-to-clade-out.",
    )
    parser.add_argument(
        "--acceptor-superclass-out",
        help="Optional path to write an iTOL DATASET_BINARY file for acceptor superclasses",
    )
    parser.add_argument(
        "--color-choices",
        default="data/reference/color/color_choices.json",
        help="Path to color choices JSON (used for superclass colors).",
    )
    parser.add_argument(
        "--og-range-colors",
        default="#6A00A7,#B02A8F,#E06461,#FCA635",
        help="Comma-separated colors for OG ranges (darkest to lightest; hex or rgba).",
    )
    parser.add_argument(
        "--og-range-alpha",
        type=float,
        default=1.0,
        help="Opacity to apply to hex colors in --og-range-colors.",
    )
    parser.add_argument(
        "--og-range-lighten",
        type=float,
        default=0.5,
        help="Blend hex colors toward white by this factor.",
    )
    parser.add_argument(
        "--outgroup",
        default="Cbra_HQT-like_GBG71902.1",
        help="Outgroup leaf name used to root the tree before OG labeling",
    )
    parser.add_argument(
        "--og-rotate",
        action="store_true",
        help="Rotate clades with ete3 to cluster shared acceptor superclasses within shared lineages.",
    )
    parser.add_argument("--display-tip-order", type=Path,
                        help="One reference tip per line for clockwise ordering by sibling rotation")
    parser.add_argument("--separate-adjacent-og-colors", action="store_true",
                        help="Give touching OG sectors different colors from the supplied palette")
    parser.add_argument("--clade-tip", nargs=2, action="append", default=[], metavar=("CLADE", "TIP"),
                        help="Include a tip in the displayed clade's common ancestor")
    parser.add_argument(
        "--output-tree-rotate",
        help="Optional path to write a rotated Newick tree (ete3).",
    )
    parser.add_argument(
        "--og-report",
        action="store_true",
        help="Print OG color assignments with parent/child relationships.",
    )
    args = parser.parse_args()

    tree = parse_tree(args.tree)
    outgroup = tree.find_any(name=args.outgroup)
    if outgroup is None:
        print(
            f"Warning: outgroup {args.outgroup} not found in tree; leaving unrooted.",
            file=sys.stderr,
        )
    else:
        outgroup_length = outgroup.branch_length
        tree.root_with_outgroup(outgroup)
        rooted_outgroup = tree.find_any(name=args.outgroup)
        if (
            rooted_outgroup is not None
            and rooted_outgroup.is_terminal()
            and outgroup_length not in (None, 0)
            and (rooted_outgroup.branch_length in (None, 0))
        ):
            rooted_outgroup.branch_length = outgroup_length
    if args.display_tip_order:
        order_display_tips(tree, args.display_tip_order.read_text().splitlines())
    leaves = [term.name for term in tree.get_terminals() if term.name]
    if not leaves:
        sys.exit("No leaf labels found in tree file.")

    with open(args.json_db) as handle:
        data = json.load(handle)

    extra_donor_types = {}
    extra_superclasses = {}
    extra_og_updates = {}
    extra_missing = set()
    if args.extra_seq_tsv:
        leaf_set = set(leaves)
        for path in args.extra_seq_tsv:
            for entry in parse_extra_sequences(path):
                seq_id = entry["id"]
                if not seq_id:
                    continue
                if seq_id not in leaf_set:
                    extra_missing.add(seq_id)
                    continue
                og = entry.get("og") or ""
                if og and og.upper() not in {"NA", "N/A"}:
                    extra_og_updates[seq_id] = og
                donor_types = entry.get("donor_types") or []
                if donor_types:
                    extra_donor_types[seq_id] = donor_type_flags(donor_types)
                acceptor_supers = entry.get("acceptor_superclasses") or []
                if acceptor_supers:
                    extra_superclasses[seq_id] = set(acceptor_supers)
        if extra_missing:
            missing_list = ", ".join(sorted(extra_missing))
            print(
                f"Warning: {len(extra_missing)} extra sequence IDs not found in tree and were skipped: "
                f"{missing_list}",
                file=sys.stderr,
            )
        if extra_og_updates:
            apply_extra_ogs(data, extra_og_updates)

    enzyme_types, missing = donor_types_by_enzyme(data)
    if extra_donor_types:
        for enzyme_id, flags in extra_donor_types.items():
            current = enzyme_types.get(enzyme_id, (False, False))
            enzyme_types[enzyme_id] = (current[0] or flags[0], current[1] or flags[1])
    write_itol_binary(leaves, enzyme_types, args.donor_type_out)
    if args.acceptor_superclass_out:
        superclasses, superclass_colors, enzyme_superclasses = acceptor_superclasses_by_enzyme(
            data,
            args.color_choices,
            extra_superclasses,
        )
        write_itol_acceptor_superclass_binary(
            leaves,
            superclasses,
            superclass_colors,
            enzyme_superclasses,
            args.acceptor_superclass_out,
        )

    og_lcas = []
    if (
        args.output_tree
        or args.output_tree_rotate
        or args.og_range_out
        or args.og_to_clade
        or args.og_to_clade_out
    ):
        og_lcas = collect_og_lcas(tree, data)
        build_og_hierarchy(tree, og_lcas)

    if args.og_range_out:
        if not args.output_tree:
            print(
                "Warning: OG ranges reference LCA node IDs; "
                "use --output-tree and upload that tree to iTOL.",
                file=sys.stderr,
            )
        if og_lcas:
            raw_colors = [c for c in args.og_range_colors.split(",") if c.strip()]
            colors = normalize_colors(
                raw_colors,
                args.og_range_alpha,
                args.og_range_lighten,
            )
            if len(colors) != len(raw_colors):
                print(
                    "Warning: some colors were invalid and have been skipped.",
                    file=sys.stderr,
                )
            if not colors:
                sys.exit("No valid colors provided for OG ranges.")
            assign_colors_by_hierarchy(tree, og_lcas, len(colors))
            og_ranges = og_ranges_by_lca(tree, og_lcas)
            # TEMP EDGE CASE: force OG0000288 range to third-darkest to avoid a known adjacency clash.
            for entry in og_ranges:
                if "OG0000288" in entry.get("ogs", []):
                    forced_index = min(2, len(colors) - 1)
                    entry["color_index"] = forced_index
                    entry["color"] = colors[forced_index]
            if not args.single_seq_og_no_white_range:
                leaf_order = [term.name for term in tree.get_terminals() if term.name]
                leaf_index = {name: idx for idx, name in enumerate(leaf_order)}
                single_ogs = collect_single_og_leaves(tree, data)
                multi_ogs = {item["og"] for item in og_lcas}
                for og, leaf in single_ogs.items():
                    if og in multi_ogs or leaf not in leaf_index:
                        continue
                    og_ranges.append(
                        {
                            "node_id": leaf,
                            "start_idx": leaf_index[leaf],
                            "end_idx": leaf_index[leaf],
                            "og_desc_depth": 0,
                            "color_index": 0,
                            "ogs": [og],
                            "label": "",
                            "color": "#ffffff",
                        }
                    )
            if args.separate_adjacent_og_colors:
                separate_adjacent_og_colors(tree, og_ranges, colors)
            if args.og_report:
                report_og_colors(og_lcas, og_ranges, colors)
            write_itol_ranges(og_ranges, args.og_range_out, colors)
            used_colors = len({item.get("color_index") for item in og_ranges})
            print(f"OG range coloring used {used_colors} colors.")

    clade_nodes = {}
    subclade_nodes = {}
    if args.og_to_clade:
        clade_nodes, subclade_nodes = build_clade_label_nodes(
            tree,
            og_lcas,
            args.og_to_clade,
            args.clade_tip,
        )
        clade_labels = build_clade_label_annotations(tree, og_lcas, clade_nodes, subclade_nodes)
        if clade_labels:
            raw_colors = [c for c in args.og_range_colors.split(",") if c.strip()]
            colors = normalize_colors(
                raw_colors,
                args.og_range_alpha,
                args.og_range_lighten,
            )
            assign_clade_range_colors(clade_labels, colors)
            write_itol_ranges_for_labels(clade_labels, args.clade_label_out, "clade_ranges")
            print(f"Wrote iTOL range dataset to {args.clade_label_out}")
            if args.clade_no_subclade_range_out:
                clade_only_ranges = [
                    item for item in clade_labels if item.get("kind") == "clade"
                ]
                if clade_only_ranges:
                    write_itol_outline_ranges_for_labels(
                        clade_only_ranges,
                        args.clade_no_subclade_range_out,
                        "clade_only_ranges",
                        "rgba(255,255,255,0)",
                    )
                    print(
                        f"Wrote clade outline range dataset to {args.clade_no_subclade_range_out}"
                    )
                else:
                    print(
                        "Warning: no clade ranges were generated.",
                        file=sys.stderr,
                    )
        else:
            print("Warning: no clade labels generated from --og-to-clade.", file=sys.stderr)

    if args.og_to_clade_out:
        if not args.og_to_clade:
            print(
                "Warning: --og-to-clade-out requires --og-to-clade; skipping.",
                file=sys.stderr,
            )
        elif not clade_nodes:
            print(
                "Warning: no clade nodes derived from --og-to-clade; skipping data/orthology/clade TSV.",
                file=sys.stderr,
            )
        else:
            rows = build_sequence_og_clade_rows(tree, data, clade_nodes)
            if rows:
                write_sequence_og_clade_tsv(rows, args.og_to_clade_out)
                print(f"Wrote data/orthology/clade sequence TSV to {args.og_to_clade_out}")
            else:
                print(
                    "Warning: no characterized sequences found for data/orthology/clade TSV.",
                    file=sys.stderr,
                )

    if args.output_tree:
        preserve_bootstrap_comments(tree)
        Phylo.write(tree, args.output_tree, "newick")

    if args.og_rotate:
        if not args.output_tree_rotate:
            print(
                "Warning: --og-rotate set but --output-tree-rotate not provided; skipping rotation.",
                file=sys.stderr,
            )
        else:
            rotate_tree_with_ete(
                tree,
                data,
                args.output_tree_rotate,
                args.color_choices,
                args.og_to_clade,
                extra_superclasses,
            )

    if missing:
        missing_list = ", ".join(sorted(missing))
        print(
            f"Warning: {len(missing)} donor compounds missing from compounds list: {missing_list}",
            file=sys.stderr,
        )

    print(f"Wrote iTOL binary dataset to {args.donor_type_out}")


if __name__ == "__main__":
    main()
