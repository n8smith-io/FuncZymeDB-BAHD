#!/usr/bin/env python3
"""
Generate a donor → acceptor-superclass network where each acceptor node
represents an NPClassifier superclass (with pathway fallback) and edge
weights capture the number of unique acceptor compounds per donor. Optionally,
also render a donor (x) versus acceptor category (y) heatmap that applies
hierarchical clustering to both axes, overlays the dendrogram structure on the
opposite side of each label set, and colors counts with a yellow-to-magenta
gradient.

Example usage:
    python code/viz/acceptor_superclass_donor_network.py \
        data/database/BAHDv8.pfam.og.struct.json \
        --output-plot acc_don_net/figures/acc_superclass_don_net.pdf \
        --figure-size 15 9 \
        --heatmap-output acc_don_net/figures/acc_superclass_don_heatmap.pdf \
        --heatmap-size 12 8 \
        --edge-tsv acc_don_net/acc_superclass_don_edges.tsv \
        --centrality-output acc_don_net/acc_superclass_don_centrality.tsv \
        --color-choices data/reference/color/color_choices.json \
        --show-labels donor 3 \
        --size-mode linear \
        --node-size-scale 1 \
        --layout-method spring \
        --spring-method energy \
        --spring-k 1 \
        --gravity 1 \
        --layout-weighted \
        --weight-mode linear \
        --edge-width-mode linear
"""

import argparse
import inspect
import json
import math
import warnings
from collections import defaultdict
from pathlib import Path
from typing import Dict, Iterable, List, Mapping, Optional, Set, Tuple

import matplotlib.pyplot as plt
import networkx as nx
import numpy as np
from matplotlib.lines import Line2D
from matplotlib.patches import Ellipse, Patch
from matplotlib.colors import LogNorm

FONT_FAMILY = ["Arial", "Helvetica", "DejaVu Sans"]
AXIS_LABEL_ROTATION = 35

plt.rcParams.update(
    {
        "pdf.fonttype": 42,
        "ps.fonttype": 42,
        "font.family": "sans-serif",
        "font.sans-serif": FONT_FAMILY,
    }
)

SPRING_LAYOUT_PARAMS = set(inspect.signature(nx.spring_layout).parameters)
SUPPORTS_SPRING_METHOD = "method" in SPRING_LAYOUT_PARAMS
SUPPORTS_SPRING_GRAVITY = "gravity" in SPRING_LAYOUT_PARAMS

NA_VALUES = {"", "NA", "N/A", None}
FREE_COA_NAMES = {"coa", "coash", "coa-sh", "hs-coa", "coenzyme a"}
UNCLASSIFIED_SUPERCLASS = "Unclassified"
UNCLASSIFIED_COLOR = "#f0f0f0"
PATHWAY_SUFFIX = " (p)"

HEATMAP_COLORMAP = plt.get_cmap("plasma").copy()
HEATMAP_COLORMAP.set_bad("#ffffff")


def load_database(json_path: Path) -> Dict[str, dict]:
    """Load the full enzyme JSON database."""
    with json_path.open("r", encoding="utf-8") as handle:
        payload = json.load(handle)
    return payload


def load_color_choices(path: Path | None) -> Dict[str, str]:
    """Read a color mapping JSON file keyed by superclass or pathway."""
    if path is None:
        return {}
    if not path.is_file():
        raise FileNotFoundError(f"Color choices file not found: {path}")
    try:
        with path.open("r", encoding="utf-8") as handle:
            payload = json.load(handle)
    except json.JSONDecodeError as exc:
        raise ValueError(f"Failed to parse color choices JSON at {path}: {exc}") from exc
    color_lookup: Dict[str, str] = {}
    for block in ("superclasses", "pathways"):
        entries = payload.get(block) or {}
        if not isinstance(entries, dict):
            continue
        for name, details in entries.items():
            if not isinstance(details, dict):
                continue
            hex_color = details.get("hex")
            if isinstance(hex_color, str) and hex_color:
                color_lookup[str(name)] = hex_color
    return color_lookup


def normalize_npclassifier_field(values: Iterable[str] | str | None) -> List[str]:
    """Normalize NPClassifier list/string fields by removing NA markers."""
    if values is None:
        return []
    if isinstance(values, str):
        iter_values: Iterable[str] = [values]
    else:
        iter_values = values
    cleaned: List[str] = []
    for raw in iter_values:
        if not isinstance(raw, str):
            continue
        item = raw.strip()
        if not item or item.upper() in NA_VALUES:
            continue
        cleaned.append(item)
    return cleaned


def resolve_superclass_label(record: Mapping[str, object]) -> str:
    """Prefer NPClassifier superclasses, fall back to pathways, else Unclassified."""
    npclassifier = record.get("npclassifier") or {}
    super_candidates = normalize_npclassifier_field(npclassifier.get("superclass_results"))
    pathway_candidates = normalize_npclassifier_field(npclassifier.get("pathway_results"))
    if super_candidates:
        return super_candidates[0]
    if pathway_candidates:
        return f"{pathway_candidates[0]}{PATHWAY_SUFFIX}"
    return UNCLASSIFIED_SUPERCLASS


def build_compound_alias_lookup(compounds: Mapping[str, Mapping]) -> Tuple[Dict[str, str], Dict[str, str]]:
    """Return lookup tables mapping any alias to its canonical name and superclass."""
    alias_to_primary: Dict[str, str] = {}
    alias_to_superclass: Dict[str, str] = {}
    for compound_name, info in compounds.items():
        primary = str(info.get("canonical_name") or compound_name)
        label = resolve_superclass_label(info)
        names = {compound_name, primary}
        for alt in info.get("alternative_names") or []:
            if isinstance(alt, str) and alt:
                names.add(alt)
        for name in names:
            alias_to_primary[name] = primary
            alias_to_superclass[name] = label
    return alias_to_primary, alias_to_superclass


def extract_superclass_lookup(
    compounds: Dict[str, dict]
) -> Tuple[Dict[str, str], Dict[str, str]]:
    """Return (alias -> superclass label, alias -> canonical name) lookups."""
    alias_to_primary, alias_to_superclass = build_compound_alias_lookup(compounds)
    return alias_to_superclass, alias_to_primary


def extract_donor_traits(compounds: Dict[str, dict]) -> Dict[str, Dict[str, bool]]:
    """Build a lookup of compound names to donor trait flags."""
    traits: Dict[str, Dict[str, bool]] = {}
    for compound_name, info in compounds.items():
        flags = {
            "aromatic": bool(info.get("aromatic")),
            "aliphatic": bool(info.get("aliphatic")),
        }
        names = {compound_name}
        canonical = info.get("canonical_name")
        if canonical:
            names.add(canonical)
        for alt in info.get("alternative_names") or []:
            names.add(alt)
        for name in names:
            if name not in traits:
                traits[name] = flags.copy()
            else:
                existing = traits[name]
                existing["aromatic"] = existing["aromatic"] or flags["aromatic"]
                existing["aliphatic"] = existing["aliphatic"] or flags["aliphatic"]
    return traits




def identify_sequence_backed_enzymes(enzymes: Dict[str, dict]) -> Set[str]:
    """Return enzyme IDs that have at least one associated sequence accession."""
    backed: Set[str] = set()
    for enzyme_id, enzyme in enzymes.items():
        seq_ids = enzyme.get("sequence_ids") or {}
        has_accession = any(
            value and str(value).strip().upper() not in {"NA", "N/A"}
            for value in seq_ids.values()
        )
        if has_accession or enzyme.get("manual_seq"):
            backed.add(enzyme_id)
    return backed


def build_reaction_doi_lookup(enzymes: Mapping[str, Mapping]) -> Dict[str, Set[str]]:
    """Map reaction row indices to the DOIs cited for those experiments."""
    doi_lookup: Dict[str, Set[str]] = defaultdict(set)
    for enzyme in enzymes.values():
        citations = enzyme.get("citations") or []
        for citation in citations:
            doi_raw = citation.get("DOI")
            if not isinstance(doi_raw, str):
                continue
            doi = doi_raw.strip()
            if not doi or doi.upper() in NA_VALUES:
                continue
            row_indices = citation.get("row_index") or []
            if isinstance(row_indices, str):
                row_iterable = [row_indices]
            else:
                row_iterable = row_indices
            for idx in row_iterable:
                if not idx:
                    continue
                doi_lookup[str(idx)].add(doi)
    return doi_lookup


def build_donor_superclass_edges(
    reactions: Dict[str, dict],
    alias_to_superclass: Mapping[str, str],
    alias_to_primary: Mapping[str, str],
    excluded_compounds: Set[str],
    allowed_enzymes: Optional[Set[str]] = None,
    reaction_dois: Optional[Mapping[str, Set[str]]] = None,
    allowed_donors: Optional[Set[str]] = None,
) -> Tuple[
    Dict[Tuple[str, str], Dict[str, Set[str]]],
    Dict[str, Set[str]],
    Dict[str, Set[str]],
]:
    """Collect donor → category connections, optionally restricting canonical donor names."""

    def _normalize(name: str) -> str:
        if not name:
            return ""
        name = name.strip()
        primary = alias_to_primary.get(name, name)
        # Free CoA sometimes appears on the input side of reverse reactions.
        # Match the entire name so acyl-CoA and acyl-glucose names are kept.
        if any(value.upper() in NA_VALUES or
               value.strip("() ").casefold() in FREE_COA_NAMES for value in (name, primary)):
            return ""
        return primary

    normalized_exclusions = {
        normalized
        for compound in excluded_compounds
        for normalized in {compound, _normalize(compound)}
        if normalized
    }

    def _is_excluded(name: str) -> bool:
        if not name:
            return True
        return name in normalized_exclusions or name in excluded_compounds

    edges: Dict[Tuple[str, str], Dict[str, Set[str]]] = defaultdict(
        lambda: {"compounds": set(), "reactions": set(), "enzymes": set(), "dois": set()}
    )
    donor_acceptor_sets: Dict[str, Set[str]] = defaultdict(set)
    superclass_members: Dict[str, Set[str]] = defaultdict(set)

    for reaction_id, reaction in reactions.items():
        enzyme_id = reaction.get("enzyme_id")
        if allowed_enzymes is not None and enzyme_id not in allowed_enzymes:
            continue
        donors_raw = reaction.get("donors") or []
        acceptors_raw = reaction.get("acceptors") or []
        donors: List[str] = []
        for donor in donors_raw:
            normalized = _normalize(donor)
            if not normalized or _is_excluded(normalized):
                continue
            if allowed_donors is not None and normalized not in allowed_donors:
                continue
            donors.append(normalized)
        acceptors: List[Tuple[str, str]] = []
        for acceptor in acceptors_raw:
            normalized = _normalize(acceptor)
            if not normalized or _is_excluded(normalized):
                continue
            superclass = alias_to_superclass.get(normalized, UNCLASSIFIED_SUPERCLASS)
            acceptors.append((normalized, superclass))
        if not donors or not acceptors:
            continue
        reaction_key = str(reaction_id)
        doi_values: Set[str] = set()
        if reaction_dois is not None:
            doi_values = set(reaction_dois.get(reaction_key, set()))
        for donor in donors:
            for acceptor_name, superclass in acceptors:
                key = (donor, superclass)
                edge_entry = edges[key]
                edge_entry["compounds"].add(acceptor_name)
                edge_entry["reactions"].add(reaction_key)
                if enzyme_id:
                    edge_entry["enzymes"].add(str(enzyme_id))
                if doi_values:
                    edge_entry["dois"].update(doi_values)
                donor_acceptor_sets[donor].add(acceptor_name)
                superclass_members[superclass].add(acceptor_name)

    return edges, donor_acceptor_sets, superclass_members


def build_graph(
    edges: Dict[Tuple[str, str], Dict[str, Set[str]]],
    donor_traits: Dict[str, Dict[str, bool]],
    donor_acceptors: Mapping[str, Set[str]],
    superclass_members: Mapping[str, Set[str]],
) -> nx.Graph:
    """Construct an undirected graph connecting donors to acceptor superclasses."""
    graph = nx.Graph()
    for (donor, superclass), edge_details in edges.items():
        flags = donor_traits.get(donor, {})
        donor_unique = len(donor_acceptors.get(donor, set()))
        if donor not in graph:
            graph.add_node(
                donor,
                type="donor",
                superclass=None,
                aromatic=flags.get("aromatic", False),
                aliphatic=flags.get("aliphatic", False),
                unique_compounds=donor_unique,
            )
        else:
            node_data = graph.nodes[donor]
            node_data.setdefault("type", "donor")
            node_data.setdefault("superclass", None)
            node_data["aromatic"] = node_data.get("aromatic") or flags.get(
                "aromatic", False
            )
            node_data["aliphatic"] = node_data.get("aliphatic") or flags.get(
                "aliphatic", False
            )
            node_data["unique_compounds"] = donor_unique
        acceptor_unique = len(superclass_members.get(superclass, set()))
        if superclass not in graph:
            graph.add_node(
                superclass,
                type="acceptor",
                superclass=superclass,
                unique_compounds=acceptor_unique,
            )
        else:
            node_data = graph.nodes[superclass]
            node_data["type"] = "acceptor"
            node_data["superclass"] = superclass
            node_data["unique_compounds"] = acceptor_unique
        compound_list = sorted(edge_details.get("compounds", []))
        graph.add_edge(
            donor,
            superclass,
            weight=len(compound_list),
            compounds=compound_list,
            reactions=sorted(edge_details.get("reactions", [])),
            enzymes=sorted(edge_details.get("enzymes", [])),
            dois=sorted(edge_details.get("dois", [])),
        )
    return graph


def filter_edges_by_weight(graph: nx.Graph, min_weight: int, max_weight: Optional[int]) -> nx.Graph:
    """Return a copy of the graph retaining edges within the specified weight bounds."""
    def _in_bounds(weight: int) -> bool:
        if weight < max(min_weight, 1):
            return False
        if max_weight is not None and weight > max_weight:
            return False
        return True

    keep_edges = [
        (u, v)
        for u, v, data in graph.edges(data=True)
        if _in_bounds(data.get("weight", 1))
    ]
    filtered = nx.Graph()
    filtered.add_nodes_from(graph.nodes(data=True))
    filtered.add_edges_from((u, v, graph[u][v]) for u, v in keep_edges)
    filtered.remove_nodes_from(list(nx.isolates(filtered)))
    return filtered


def filter_nodes_by_degree(graph: nx.Graph, min_connections: int, max_connections: Optional[int]) -> nx.Graph:
    """Return a subgraph keeping nodes with degree within the specified bounds."""
    min_connections = max(min_connections, 1)
    keep_nodes = [
        n
        for n, degree in graph.degree()
        if degree >= min_connections and (max_connections is None or degree <= max_connections)
    ]
    return graph.subgraph(keep_nodes).copy()


def plot_graph(
    graph: nx.Graph,
    output_path: Path,
    layout_method: str,
    figure_size: Tuple[float, float],
    seed: int,
    iterations: int,
    gravity: float,
    label_mode: Optional[str],
    spring_method: Optional[str],
    k: Optional[float],
    threshold: float,
    scale: Optional[float],
    center: Optional[Tuple[float, float]],
    dim: int,
    size_mode: str,
    weight_mode: str,
    edge_width_mode: str,
    use_layout_weights: bool,
    draw_donor_ellipses: bool,
    color_lookup: Mapping[str, str] | None = None,
    label_min_degree: int = 1,
    node_size_scale: float = 1.0,
) -> None:
    """Render the donor-acceptor network using the requested layout."""
    if graph.number_of_nodes() == 0:
        raise ValueError("No nodes remain in the graph after filtering; nothing to plot.")

    layout_weight_attr = "weight"
    apply_layout_weights = layout_method == "spring" and use_layout_weights
    if apply_layout_weights and weight_mode != "linear":
        layout_weight_attr = "__layout_weight"
        for u, v, data in graph.edges(data=True):
            base_weight = data.get("weight", 1.0)
            if weight_mode == "log":
                transformed = math.log1p(base_weight)
            elif weight_mode == "sqrt":
                transformed = math.sqrt(base_weight)
            else:
                transformed = base_weight
            data[layout_weight_attr] = transformed

    if layout_method == "spring":
        spring_method = spring_method or "auto"
        if spring_method == "energy":
            if not SUPPORTS_SPRING_METHOD:
                raise RuntimeError(
                    "spring_layout(method='energy') is not supported by this NetworkX version. "
                    "Try upgrading NetworkX or omit --spring-method energy."
                )
            try:
                import scipy  # noqa: F401
            except ImportError as exc:
                raise RuntimeError(
                    "spring_layout(method='energy') requires SciPy, which is not installed."
                ) from exc

        layout_kwargs = dict(
            seed=seed,
            iterations=iterations,
            threshold=threshold,
            dim=dim,
        )
        if apply_layout_weights:
            layout_kwargs["weight"] = layout_weight_attr
        if k is not None:
            layout_kwargs["k"] = k
        if scale is not None:
            layout_kwargs["scale"] = scale
        if center is not None:
            layout_kwargs["center"] = center
        if SUPPORTS_SPRING_METHOD:
            layout_kwargs["method"] = spring_method
        elif spring_method != "force":
            raise RuntimeError(
                "This NetworkX version does not allow selecting spring_layout methods. "
                "Remove --spring-method or upgrade NetworkX."
            )
        if SUPPORTS_SPRING_GRAVITY:
            layout_kwargs["gravity"] = gravity
        elif gravity != 1.0:
            warnings.warn(
                "Ignoring --gravity option because this NetworkX version does not support it.",
                RuntimeWarning,
            )
        pos = nx.spring_layout(graph, **layout_kwargs)
    elif layout_method == "spectral":
        pos = nx.spectral_layout(
            graph,
            weight="weight",
            dim=2,
        )
    else:
        raise ValueError(f"Unsupported layout method: {layout_method}")

    if apply_layout_weights and weight_mode != "linear":
        for u, v in graph.edges():
            graph[u][v].pop(layout_weight_attr, None)

    node_types = nx.get_node_attributes(graph, "type")
    donors = [n for n, t in node_types.items() if t == "donor"]
    acceptors = [n for n, t in node_types.items() if t == "acceptor"]

    def _scaled_node_size(unique_count: float, node_type: Optional[str]) -> float:
        """Scale acceptors per size_mode while keeping donors fixed."""
        if node_type == "donor":
            return 260.0
        unique_count = max(1.0, float(unique_count or 1.0))
        if size_mode == "uniform":
            return 320.0
        if size_mode == "sqrt":
            return 180.0 + 55.0 * math.sqrt(unique_count)
        if size_mode == "log":
            return 170.0 + 45.0 * math.log10(unique_count + 1.0)
        return 160.0 + 30.0 * unique_count

    node_sizes: Dict[str, float] = {}
    for node in graph.nodes():
        unique_count = graph.nodes[node].get("unique_compounds", 1)
        node_type = graph.nodes[node].get("type")
        node_sizes[node] = _scaled_node_size(unique_count, node_type)
    if node_size_scale != 1.0:
        for node in node_sizes:
            node_sizes[node] *= max(node_size_scale, 0.01)

    edge_weights = [graph[u][v]["weight"] for u, v in graph.edges()]
    def _edge_width(weight: float) -> float:
        base = 1.2
        if edge_width_mode == "uniform":
            return base
        if edge_width_mode == "linear":
            return base + 0.45 * max(weight, 0)
        if edge_width_mode == "sqrt":
            return base + 0.8 * math.sqrt(max(weight, 0))
        return base + 0.8 * math.log1p(max(weight, 0))

    edge_widths: List[float] = [_edge_width(weight) for weight in edge_weights]

    plt.figure(figsize=figure_size)
    ax = plt.gca()

    def _set_zorder(artist, value: float) -> None:
        if artist is None:
            return
        if isinstance(artist, (list, tuple)):
            for art in artist:
                if hasattr(art, "set_zorder"):
                    art.set_zorder(value)
        else:
            if hasattr(artist, "set_zorder"):
                artist.set_zorder(value)

    ellipse_handles: List[Patch] = []
    if draw_donor_ellipses:
        def _add_trait_ellipse(nodes: Iterable[str], color: str, label: str) -> Optional[Patch]:
            coords = [pos[n] for n in nodes if n in pos]
            if not coords:
                return None
            xs = [c[0] for c in coords]
            ys = [c[1] for c in coords]
            min_x, max_x = min(xs), max(xs)
            min_y, max_y = min(ys), max(ys)
            center_x = (min_x + max_x) / 2.0
            center_y = (min_y + max_y) / 2.0
            width = max(max_x - min_x, 0.1) * 1.4
            height = max(max_y - min_y, 0.1) * 1.4
            ellipse = Ellipse(
                (center_x, center_y),
                width=width,
                height=height,
                facecolor=color,
                edgecolor=color,
                alpha=0.12,
                linewidth=0.8,
                linestyle="--",
                zorder=0,
            )
            ax.add_patch(ellipse)
            return Patch(
                facecolor=color,
                edgecolor=color,
                alpha=0.12,
                linestyle="--",
                label=label,
            )

        aromatic_donors = [n for n in donors if graph.nodes[n].get("aromatic")]
        aliphatic_donors = [n for n in donors if graph.nodes[n].get("aliphatic")]
        aromatic_patch = _add_trait_ellipse(
            aromatic_donors, "#d62728", "Aromatic Donors"
        )
        if aromatic_patch:
            ellipse_handles.append(aromatic_patch)
        aliphatic_patch = _add_trait_ellipse(
            aliphatic_donors, "#2ca02c", "Aliphatic Donors"
        )
        if aliphatic_patch:
            ellipse_handles.append(aliphatic_patch)
    else:
        aromatic_donors = [n for n in donors if graph.nodes[n].get("aromatic")]
        aliphatic_donors = [n for n in donors if graph.nodes[n].get("aliphatic")]

    edge_collection = nx.draw_networkx_edges(
        graph,
        pos,
        alpha=0.35,
        width=edge_widths,
        edge_color="#aaaaaa",
    )
    _set_zorder(edge_collection, 1)
    superclass_lookup = {
        n: graph.nodes[n].get("superclass", "Unassigned") for n in acceptors
    }
    unique_superclasses = sorted({superclass_lookup[n] for n in acceptors})
    if UNCLASSIFIED_SUPERCLASS in unique_superclasses:
        unique_superclasses = [
            name for name in unique_superclasses if name != UNCLASSIFIED_SUPERCLASS
        ] + [UNCLASSIFIED_SUPERCLASS]
    cmap = plt.get_cmap("tab20", max(1, len(unique_superclasses)))
    fallback_colors = cmap(range(len(unique_superclasses)))
    color_lookup = color_lookup or {}

    def _resolve_superclass_color(label: str, default_color):
        if color_lookup:
            candidates = [label]
            if label.endswith(PATHWAY_SUFFIX):
                candidates.append(label[: -len(PATHWAY_SUFFIX)])
            for candidate in candidates:
                hex_color = color_lookup.get(candidate)
                if hex_color:
                    return hex_color
        if label == UNCLASSIFIED_SUPERCLASS:
            return UNCLASSIFIED_COLOR
        return default_color

    class_to_color = {
        superclass: _resolve_superclass_color(superclass, fallback_colors[idx])
        for idx, superclass in enumerate(unique_superclasses)
    }
    singleton_tags: Dict[str, int] = {}
    singleton_superclasses = sorted(
        name for name in acceptors if graph.nodes[name].get("unique_compounds", 0) == 1
    )
    for idx, name in enumerate(singleton_superclasses, start=1):
        singleton_tags[name] = idx
    acceptor_colors = [class_to_color[superclass_lookup[n]] for n in acceptors]
    acceptor_nodes = nx.draw_networkx_nodes(
        graph,
        pos,
        nodelist=acceptors,
        node_color=acceptor_colors,
        node_size=[node_sizes[n] for n in acceptors],
        edgecolors="#000000",
        linewidths=1.0,
    )
    _set_zorder(acceptor_nodes, 2)
    donor_nodes = nx.draw_networkx_nodes(
        graph,
        pos,
        nodelist=donors,
        node_color="#000000",
        node_size=[node_sizes[n] for n in donors],
        edgecolors="#000000",
        linewidths=1.0,
    )
    _set_zorder(donor_nodes, 3)
    if aromatic_donors:
        inner_sizes = [max(node_sizes[n] * 0.35, 40) for n in aromatic_donors]
        aromatic_nodes = nx.draw_networkx_nodes(
            graph,
            pos,
            nodelist=aromatic_donors,
            node_color="#ffffff",
            node_size=inner_sizes,
            edgecolors="#000000",
            linewidths=0.0,
        )
        _set_zorder(aromatic_nodes, 4)
    if label_mode:
        allowed_type = None if label_mode == "all" else label_mode
        degree_cutoff = max(label_min_degree, 1)
        for node, (x_coord, y_coord) in pos.items():
            node_type = graph.nodes[node].get("type", "unknown")
            if allowed_type and node_type != allowed_type:
                continue
            degree = graph.degree(node)
            if label_mode == "all" and degree < degree_cutoff:
                continue
            if label_mode in {"donor", "acceptor"} and node_type == label_mode:
                if degree < degree_cutoff:
                    continue
            font_size = 7 if node_type == "donor" else 8
            ax.annotate(
                node,
                xy=(x_coord, y_coord),
                xycoords="data",
                textcoords="offset points",
                xytext=(0.0, 0.0),
                ha="center",
                va="center",
                fontsize=font_size,
                color="#222222",
                zorder=5,
                clip_on=True,
            )
    if singleton_tags:
        for node, tag in singleton_tags.items():
            coords = pos.get(node)
            if coords is None:
                continue
            ax.annotate(
                f"{tag}",
                xy=coords,
                xycoords="data",
                textcoords="offset points",
                xytext=(0.0, 0.0),
                ha="center",
                va="center",
                fontsize=7,
                color="#111111",
                zorder=6,
                clip_on=True,
            )

    plt.title("BAHD Acceptor-Donor Reaction Network", fontsize=14)
    plt.axis("off")
    def _legend_label(name: str) -> str:
        if name in singleton_tags:
            return f"{name} ({singleton_tags[name]})"
        return name
    legend_handles: List[Patch | Line2D] = []
    legend_marker_size = 12
    legend_handles.append(
        Line2D(
            [],
            [],
            marker="o",
            linestyle="",
            markerfacecolor="#000000",
            markeredgecolor="#000000",
            markeredgewidth=1.0,
            markersize=legend_marker_size,
            label="Aliphatic Donors",
        )
    )
    if aromatic_donors:
        legend_handles.append(
            Line2D(
                [],
                [],
                marker="o",
                linestyle="",
                markerfacecolor="#ffffff",
                markeredgecolor="#000000",
                markeredgewidth=1.2,
                markersize=legend_marker_size,
                label="Aromatic Donors",
            )
        )

    def _acceptor_handle(name: str) -> Line2D:
        color = class_to_color.get(name, "#cccccc")
        return Line2D(
            [],
            [],
            marker="o",
            linestyle="",
            markerfacecolor=color,
            markeredgecolor="#000000",
            markersize=legend_marker_size,
            label=_legend_label(name),
        )

    acceptor_order = [
        name
        for name in unique_superclasses
        if name not in singleton_tags and name != UNCLASSIFIED_SUPERCLASS
    ]
    acceptor_order.sort(
        key=lambda n: (
            -graph.nodes[n].get("unique_compounds", 0),
            n.lower(),
        )
    )
    for name in acceptor_order:
        legend_handles.append(_acceptor_handle(name))

    singleton_order = sorted(
        name
        for name in singleton_tags
        if name != UNCLASSIFIED_SUPERCLASS
    )
    for name in singleton_order:
        legend_handles.append(_acceptor_handle(name))

    if UNCLASSIFIED_SUPERCLASS in unique_superclasses:
        legend_handles.append(_acceptor_handle(UNCLASSIFIED_SUPERCLASS))
    all_handles = legend_handles + ellipse_handles
    unique_handles: List[Patch | Line2D] = []
    seen_labels = set()
    for handle in all_handles:
        label = handle.get_label()
        if not label or label in seen_labels:
            continue
        unique_handles.append(handle)
        seen_labels.add(label)
    legend = plt.legend(
        handles=unique_handles,
        scatterpoints=1,
        fontsize=10,
        loc="center left",
        bbox_to_anchor=(1.02, 0.5),
        borderaxespad=0.0,
    )
    plt.tight_layout()
    output_path.parent.mkdir(parents=True, exist_ok=True)
    plt.savefig(output_path, dpi=300, bbox_inches="tight")
    plt.close()


def _alphabetical_indices(labels: List[str]) -> List[int]:
    return sorted(range(len(labels)), key=lambda idx: labels[idx].lower())


def _plot_scaled_dendrogram(
    ax: plt.Axes,
    linkage_matrix: Optional[np.ndarray],
    orientation: str,
    leaf_count: int,
    invert_vertical: bool = False,
) -> bool:
    """Draw a dendrogram whose leaf coordinates align with the heatmap grid."""
    if linkage_matrix is None or leaf_count <= 1:
        ax.axis("off")
        return False
    try:
        from scipy.cluster.hierarchy import dendrogram
    except ImportError:
        warnings.warn(
            "SciPy not installed; skipping dendrogram overlays on heatmap.",
            RuntimeWarning,
        )
        ax.axis("off")
        return False

    dend = dendrogram(
        linkage_matrix,
        orientation=orientation,
        no_plot=True,
        color_threshold=None,
    )
    if not dend.get("icoord"):
        ax.axis("off")
        return False

    def _scale(coords: List[float]) -> List[float]:
        # Default SciPy coordinates place leaves at 5, 15, 25, ...;
        # rescale so leaves fall on integer grid positions.
        return [((value - 5.0) / 10.0) for value in coords]

    max_height = max((max(vals) for vals in dend["dcoord"]), default=0.0)
    pad = max_height * 0.05 if max_height > 0 else 0.1
    color = "#4d4d4d"
    linewidth = 1.0

    for icoord, dcoord in zip(dend["icoord"], dend["dcoord"]):
        scaled = _scale(icoord)
        if orientation in {"top", "bottom"}:
            xs = scaled
            ys = dcoord if orientation == "top" else [-val for val in dcoord]
        else:
            xs = dcoord if orientation == "right" else [-val for val in dcoord]
            ys = scaled
        ax.plot(xs, ys, color=color, linewidth=linewidth)

    if orientation in {"top", "bottom"}:
        ax.set_xlim(-0.5, leaf_count - 0.5)
        upper = max_height + pad
        lower = -pad
        if orientation == "top":
            ax.set_ylim(upper, lower)
        else:
            ax.set_ylim(lower, upper)
        if invert_vertical and orientation == "top":
            ax.invert_yaxis()
    else:
        limit = max_height + pad
        if orientation == "right":
            ax.set_xlim(0.0, limit)
        else:
            ax.set_xlim(-limit, 0.0)
        ax.set_ylim(leaf_count - 0.5, -0.5)

    ax.axis("off")
    return True


def hierarchical_axis_order(
    matrix: np.ndarray,
    labels: List[str],
) -> Tuple[List[int], Optional[np.ndarray]]:
    """Return (order, linkage) using hierarchical clustering when possible."""
    count = len(labels)
    if count <= 1 or matrix.size == 0:
        return list(range(count)), None
    safe_matrix = np.asarray(matrix, dtype=float)
    if safe_matrix.shape[0] <= 1:
        return list(range(count)), None
    try:
        from scipy.cluster.hierarchy import leaves_list, linkage
    except ImportError:
        warnings.warn(
            "SciPy not installed; falling back to alphabetical ordering for heatmap axes.",
            RuntimeWarning,
        )
        return _alphabetical_indices(labels), None
    clustering_matrix = (safe_matrix > 0).astype(float)
    try:
        linkage_result = linkage(clustering_matrix, method="average", metric="euclidean")
        order = leaves_list(linkage_result)
        return order.tolist(), linkage_result
    except Exception as exc:
        warnings.warn(
            f"Hierarchical clustering failed ({exc!r}); falling back to alphabetical ordering.",
            RuntimeWarning,
        )
        return _alphabetical_indices(labels), None


def build_heatmap_matrix(
    graph: nx.Graph,
    donor_filter: Optional[Set[str]] = None,
) -> Tuple[np.ndarray, List[str], List[str]]:
    """Construct a donor (columns) × acceptor (rows) matrix of unique compound counts."""
    donors = [
        node
        for node, data in graph.nodes(data=True)
        if data.get("type") == "donor" and (donor_filter is None or node in donor_filter)
    ]
    if donor_filter is not None and not donors:
        raise ValueError(
            "No donors remain for the heatmap after applying the --show-labels donor filter."
        )
    acceptors = [
        node for node, data in graph.nodes(data=True) if data.get("type") == "acceptor"
    ]
    donors.sort(key=lambda name: name.lower())
    acceptors.sort(key=lambda name: name.lower())
    matrix = np.zeros((len(acceptors), len(donors)), dtype=float)
    donor_index = {name: idx for idx, name in enumerate(donors)}
    acceptor_index = {name: idx for idx, name in enumerate(acceptors)}
    for donor in donors:
        neighbors = graph[donor]
        for neighbor, edge_data in neighbors.items():
            if graph.nodes[neighbor].get("type") != "acceptor":
                continue
            row_idx = acceptor_index.get(neighbor)
            col_idx = donor_index.get(donor)
            if row_idx is None or col_idx is None:
                continue
            matrix[row_idx, col_idx] = float(edge_data.get("weight", 0.0))
    return matrix, acceptors, donors


def plot_donor_acceptor_heatmap(
    graph: nx.Graph,
    output_path: Path,
    figure_size: Tuple[float, float],
    donor_filter: Optional[Set[str]] = None,
) -> None:
    """Render a donor (x) versus acceptor superclass (y) heatmap plus dendrograms."""
    matrix, acceptors, donors = build_heatmap_matrix(graph, donor_filter=donor_filter)
    if not donors or not acceptors or matrix.size == 0:
        raise ValueError(
            "Cannot draw heatmap because no donor/acceptor nodes remain after filtering."
        )
    row_order, row_linkage = hierarchical_axis_order(matrix, acceptors)
    col_order, col_linkage = hierarchical_axis_order(matrix.T, donors)
    ordered_matrix = matrix[np.ix_(row_order, col_order)]
    ordered_acceptors = [acceptors[idx] for idx in row_order]
    ordered_donors = [donors[idx] for idx in col_order]
    vmax = float(ordered_matrix.max())
    if vmax <= 0:
        vmax = 1.0
    positive_entries = ordered_matrix[ordered_matrix > 0]
    use_log_scale = positive_entries.size > 0
    if use_log_scale:
        norm_min = float(positive_entries.min())
        if norm_min <= 0:
            norm_min = 1.0
    else:
        norm_min = 1.0
    fig = plt.figure(figsize=figure_size)
    gs = fig.add_gridspec(
        nrows=2,
        ncols=3,
        width_ratios=[24, 4.5, 1.2],
        height_ratios=[3, 24],
        hspace=0.02,
        wspace=0.05,
    )
    ax_heatmap = fig.add_subplot(gs[1, 0])
    ax_donor_dend = fig.add_subplot(gs[0, 0])
    ax_acceptor_dend = fig.add_subplot(gs[1, 1])
    ax_color = fig.add_subplot(gs[:, 2])

    heatmap_data = np.ma.masked_less_equal(ordered_matrix, 0.0)
    norm = LogNorm(vmin=norm_min, vmax=vmax) if use_log_scale else None
    im = ax_heatmap.imshow(
        heatmap_data,
        aspect="auto",
        interpolation="nearest",
        cmap=HEATMAP_COLORMAP,
        vmin=None if use_log_scale else 0.0,
        vmax=None if use_log_scale else vmax,
        norm=norm,
    )
    ax_heatmap.set_xticks(np.arange(len(ordered_donors)))
    ax_heatmap.set_xticklabels(
        ordered_donors,
        rotation=AXIS_LABEL_ROTATION,
        ha="right",
        fontsize=8,
    )
    ax_heatmap.set_yticks(np.arange(len(ordered_acceptors)))
    ax_heatmap.set_yticklabels(ordered_acceptors, fontsize=9)
    ax_heatmap.set_xticks(np.arange(-0.5, len(ordered_donors), 1.0), minor=True)
    ax_heatmap.set_yticks(np.arange(-0.5, len(ordered_acceptors), 1.0), minor=True)
    ax_heatmap.tick_params(axis="x", bottom=True, top=False, labelbottom=True, length=3)
    ax_heatmap.tick_params(axis="y", left=True, right=False, labelleft=True, length=3)
    ax_heatmap.tick_params(which="minor", bottom=False, left=False)
    ax_heatmap.grid(which="minor", color="#d3d3d3", linestyle="-", linewidth=0.35)
    ax_heatmap.set_xlabel("Donor Compound")
    ax_heatmap.set_ylabel("Acceptor Category")
    ax_heatmap.set_title("BAHD Acceptor-Donor Reaction Heatmap", fontsize=14, pad=42)
    x_extent = (-0.5, len(ordered_donors) - 0.5)
    y_extent = (len(ordered_acceptors) - 0.5, -0.5)
    ax_heatmap.set_xlim(*x_extent)
    ax_heatmap.set_ylim(*y_extent)

    cbar = fig.colorbar(im, cax=ax_color)
    if use_log_scale:
        ratio = max(vmax / max(norm_min, 1e-9), 1.0)
        tick_count = max(3, min(9, int(math.log10(ratio) + 4)))
        tick_values = np.geomspace(norm_min, vmax, num=tick_count)
    else:
        tick_slots = max(3, min(10, int(max(1.0, math.ceil(vmax))) + 1))
        tick_values = np.linspace(0.0, vmax, tick_slots)
    cbar.set_ticks(tick_values)
    if use_log_scale:
        cbar.set_ticklabels([f"{val:.0f}" if val >= 1 else f"{val:.2f}" for val in tick_values])
    cbar.set_label("Unique Acceptor Compounds", rotation=270, labelpad=12)

    donor_dend = _plot_scaled_dendrogram(
        ax_donor_dend,
        col_linkage,
        orientation="top",
        leaf_count=len(ordered_donors),
        invert_vertical=True,
    )
    acceptor_dend = _plot_scaled_dendrogram(
        ax_acceptor_dend,
        row_linkage,
        orientation="right",
        leaf_count=len(ordered_acceptors),
    )
    if not donor_dend:
        ax_donor_dend.axis("off")
    if not acceptor_dend:
        ax_acceptor_dend.axis("off")

    # Dendrogram drawing can modify shared limits; reset them so the heatmap spans
    # exactly the donor/acceptor grid rather than the dendrogram coordinate scale.
    ax_heatmap.set_xlim(-0.5, len(ordered_donors) - 0.5)
    ax_heatmap.set_ylim(len(ordered_acceptors) - 0.5, -0.5)

    # Manually adjust margins so tick labels and dendrograms remain visible without
    # relying on tight_layout (which raised warnings for this GridSpec layout).
    fig.subplots_adjust(left=0.18, bottom=0.26, right=0.93, top=0.97)
    output_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(output_path, dpi=300, bbox_inches="tight")
    plt.close(fig)


def write_edge_table(
    graph: nx.Graph,
    output_path: Path,
) -> None:
    """Write an edge list TSV summarizing superclass → donor connections."""
    output_path.parent.mkdir(parents=True, exist_ok=True)
    with output_path.open("w", encoding="utf-8") as handle:
        handle.write(
            "superclass\tdonor\tunique_compounds\treaction_count\tsuperclass_compounds\treaction_ids\treaction_dois\tenzyme_ids\n"
        )
        def _edge_sort_key(item: Tuple[str, str, Mapping[str, object]]) -> Tuple[int, str, str]:
            u, v, payload = item
            node_u = graph.nodes[u]
            node_v = graph.nodes[v]
            if node_u.get("type") == "acceptor":
                acceptor_name, donor_name = u, v
            elif node_v.get("type") == "acceptor":
                acceptor_name, donor_name = v, u
            else:
                acceptor_name, donor_name = u, v
            weight = int(payload.get("weight", 0) or 0)
            return (-weight, acceptor_name.lower(), donor_name.lower())

        for u, v, data in sorted(graph.edges(data=True), key=_edge_sort_key):
            node_u = graph.nodes[u]
            node_v = graph.nodes[v]
            if node_u.get("type") == "acceptor":
                acceptor, donor = u, v
            elif node_v.get("type") == "acceptor":
                acceptor, donor = v, u
            else:
                acceptor, donor = u, v
            compounds = data.get("compounds") or []
            reactions = data.get("reactions") or []
            enzymes = data.get("enzymes") or []
            dois = data.get("dois") or []
            handle.write(
                f"{acceptor}\t{donor}\t{data.get('weight', 0)}\t"
                f"{len(reactions)}\t{','.join(compounds)}\t"
                f"{','.join(reactions)}\t{','.join(dois)}\t{','.join(enzymes)}\n"
            )


def print_connectivity_degrees(graph: nx.Graph) -> None:
    """Emit degree summaries for superclasses and donors."""
    if graph.number_of_nodes() == 0:
        print("No nodes remain after filtering; skipping connectivity summary.")
        return
    superclass_rows: List[Tuple[str, int]] = []
    donor_rows: List[Tuple[str, int, int]] = []
    for node, data in graph.nodes(data=True):
        node_type = data.get("type")
        if node_type == "acceptor":
            superclass_rows.append((node, graph.degree(node)))
        elif node_type == "donor":
            unique_compounds = int(data.get("unique_compounds", 0) or 0)
            donor_rows.append((node, graph.degree(node), unique_compounds))
    superclass_rows.sort(key=lambda item: (-item[1], item[0].lower()))
    donor_rows.sort(key=lambda item: (-item[1], -item[2], item[0].lower()))
    print("Superclass connectivity (degree = donor partners):")
    for name, degree in superclass_rows:
        print(f"  {name}: donors={degree}")
    print("Donor connectivity (superclass degree & unique compounds):")
    for name, superclass_degree, unique_compounds in donor_rows:
        print(
            f"  {name}: superclasses={superclass_degree}, unique_compounds={unique_compounds}"
        )


def summarize_centrality(
    graph: nx.Graph,
    top_n: Optional[int],
    output_path: Optional[Path],
) -> None:
    """Summarize unweighted centrality metrics for donors and acceptors."""
    if top_n is not None and top_n <= 0:
        top_n = None

    degree_c = nx.degree_centrality(graph)
    betweenness_c = nx.betweenness_centrality(graph, weight=None)
    closeness_c = nx.closeness_centrality(graph, distance=None)

    def participation_coefficient(neighbor_groups: Dict[str, int]) -> float:
        if not neighbor_groups:
            return 0.0
        total = sum(neighbor_groups.values())
        if total == 0:
            return 0.0
        sum_square = sum((count / total) ** 2 for count in neighbor_groups.values())
        return 1.0 - sum_square

    records = {"donor": [], "acceptor": []}
    for node, data in graph.nodes(data=True):
        node_type = data.get("type")
        if node_type not in records:
            continue
        partner_count = graph.degree(node)
        weight_sum = graph.degree(node, weight="weight")
        neighbors = set(graph.neighbors(node))
        neighbor_groups: Dict[str, int] = defaultdict(int)
        for nbr in neighbors:
            nbr_data = graph.nodes[nbr]
            if nbr_data.get("type") == "donor":
                if nbr_data.get("aromatic") and not nbr_data.get("aliphatic"):
                    group = "donor_aromatic"
                elif nbr_data.get("aliphatic") and not nbr_data.get("aromatic"):
                    group = "donor_aliphatic"
                else:
                    group = "donor_mixed"
            else:
                group = nbr_data.get("superclass", "acceptor_unknown")
            neighbor_groups[group] += 1
        records[node_type].append(
            {
                "node": node,
                "partners": partner_count,
                "degree_centrality": degree_c.get(node, 0.0),
                "betweenness_centrality": betweenness_c.get(node, 0.0),
                "closeness_centrality": closeness_c.get(node, 0.0),
                "participation_coefficient": participation_coefficient(neighbor_groups),
                "bridging_score": betweenness_c.get(node, 0.0)
                * participation_coefficient(neighbor_groups),
                "total_weight": weight_sum,
            }
        )

    for recs in records.values():
        recs.sort(
            key=lambda row: (
                -row["degree_centrality"],
                -row["partners"],
                row["node"],
            )
        )
        if top_n is not None:
            del recs[top_n:]

    header_cols = [
        "group",
        "node",
        "partners",
        "degree_centrality",
        "betweenness_centrality",
        "closeness_centrality",
        "participation_coefficient",
        "bridging_score",
        "total_weight",
    ]
    lines = ["\t".join(header_cols)]
    for group, recs in records.items():
        for row in recs:
            lines.append(
                (
                    f"{group}\t{row['node']}\t{row['partners']}\t"
                    f"{row['degree_centrality']:.6f}\t"
                    f"{row['betweenness_centrality']:.6f}\t"
                    f"{row['closeness_centrality']:.6f}\t"
                    f"{row['participation_coefficient']:.6f}\t"
                    f"{row['bridging_score']:.6f}\t"
                    f"{row['total_weight']}"
                )
            )

    if output_path:
        output_path.parent.mkdir(parents=True, exist_ok=True)
        output_path.write_text("\n".join(lines) + "\n", encoding="utf-8")
    else:
        print("Centrality rankings (columns: " + ", ".join(header_cols) + "):")
        for line in lines:
            print(line)

def parse_args(argv: Iterable[str] = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description=(
            "Build a donor to acceptor-superclass network (grouping acceptors by NPClassifier superclass) "
            "from the BAHD enzyme JSON database and render a force-directed or spectral layout plot. "
            "Edge weights represent unique donor/acceptor compound pairings."
        )
    )
    parser.add_argument("json_db", type=Path, help="Path to BAHD enzyme JSON database.")
    parser.add_argument(
        "--output-plot",
        nargs="?",
        type=Path,
        const=Path("donor_acceptor_network.pdf"),
        help=(
            "Optional destination for the network plot PDF. "
            "Provide a path or omit the value to use donor_acceptor_network.pdf."
        ),
    )
    parser.add_argument(
        "--edge-tsv",
        nargs="?",
        type=Path,
        const=Path("donor_superclass_edges.tsv"),
        help=(
            "Optional path to write a TSV summary of donor → acceptor-superclass edges. "
            "Provide a path or omit the value to use donor_superclass_edges.tsv."
        ),
    )
    parser.add_argument(
        "--heatmap-output",
        nargs="?",
        type=Path,
        const=Path("donor_acceptor_heatmap.pdf"),
        help=(
            "Optional path to write a donor vs acceptor superclass heatmap. "
            "Provide a path or omit the value to use donor_acceptor_heatmap.pdf."
        ),
    )
    parser.add_argument(
        "--min-weight",
        type=int,
        default=1,
        help=(
            "Retain only edges with at least this many unique acceptor compounds linked to a donor (edge weight, default: 1)."
        ),
    )
    parser.add_argument(
        "--max-weight",
        type=int,
        help=(
            "Retain only edges with at most this many unique acceptor compounds linked to a donor."
        ),
    )
    parser.add_argument(
        "--min-connections",
        type=int,
        default=1,
        help=(
            "Retain only compounds with at least this many unique partners (node degree, default: 1)."
        ),
    )
    parser.add_argument(
        "--max-connections",
        type=int,
        help="Retain only compounds with at most this many unique partners (node degree).",
    )
    parser.add_argument(
        "--figure-size",
        type=float,
        nargs=2,
        metavar=("WIDTH", "HEIGHT"),
        help="Figure size in inches for the saved plot (default: 12 9).",
    )
    parser.add_argument(
        "--heatmap-size",
        type=float,
        nargs=2,
        metavar=("WIDTH", "HEIGHT"),
        help="Figure size in inches for the donor/acceptor heatmap (default: 14 8).",
    )
    parser.add_argument(
        "--layout-method",
        required=True,
        choices=["spring", "spectral"],
        help=(
            "Layout algorithm used to position nodes. Choose 'spring' for a force-directed view "
            "or 'spectral' for a Laplacian eigenvector layout."
        ),
    )
    parser.add_argument(
        "--seed",
        type=int,
        default=0,
        help="Seed for reproducible layout initialization (default: 0).",
    )
    parser.add_argument(
        "--iterations",
        type=int,
        default=1000,
        help="Iteration count for spring_layout (default: 1000).",
    )
    parser.add_argument(
        "--gravity",
        type=float,
        default=None,
        help=(
            "Gravity parameter for spring_layout to keep components together (requires --layout-method spring; default: 1.0)."
        ),
    )
    parser.add_argument(
        "--spring-method",
        choices=["auto", "force", "energy"],
        help="spring_layout method to use (requires --layout-method spring; default: auto).",
    )
    parser.add_argument(
        "--spring-k",
        type=float,
        help="Optimal distance between nodes for spring_layout (requires --layout-method spring).",
    )
    parser.add_argument(
        "--spring-threshold",
        type=float,
        help=(
            "Relative error threshold for spring_layout convergence (requires --layout-method spring; default: 1e-4)."
        ),
    )
    parser.add_argument(
        "--spring-scale",
        type=float,
        help=(
            "Scale factor applied to layout coordinates (spring_layout scale parameter; requires --layout-method spring; default: 1.0)."
        ),
    )
    parser.add_argument(
        "--spring-center",
        type=float,
        nargs=2,
        metavar=("X", "Y"),
        help="Center point for layout rescaling as two floats (requires --layout-method spring).",
    )
    parser.add_argument(
        "--spring-dim",
        type=int,
        help="Dimension of the spring layout space (requires --layout-method spring; default: 2).",
    )
    parser.add_argument(
        "--size-mode",
        choices=["linear", "sqrt", "log", "uniform"],
        default="uniform",
        help=(
            "Node size scaling based on each node's unique compound count: linear, sqrt, log, or uniform."
        ),
    )
    parser.add_argument(
        "--node-size-scale",
        type=float,
        default=1.0,
        help="Multiply all node sizes by this factor after scaling (default: 1.0).",
    )
    parser.add_argument(
        "--weight-mode",
        choices=["linear", "log", "sqrt"],
        help=(
            "Edge weight scaling used for spring layout attraction (linear, log, or sqrt; requires --layout-method spring; default: linear)."
        ),
    )
    parser.add_argument(
        "--edge-width-mode",
        choices=["uniform", "linear", "sqrt", "log"],
        default="log",
        help="Edge width scaling applied during drawing (uniform, linear, sqrt, or log; default: log).",
    )
    parser.add_argument(
        "--layout-weighted",
        action="store_true",
        default=None,
        help="Use edge weights to influence the spring layout attraction (requires --layout-method spring).",
    )
    parser.add_argument(
        "--exclude-compound",
        action="append",
        dest="exclude_compound",
        help=(
            "Compound name to exclude from donors/acceptors. Can be supplied multiple times."
        ),
    )
    parser.add_argument(
        "--only-seq",
        action="store_true",
        help=(
            "Retain only reactions catalyzed by enzymes with at least one associated sequence accession."
        ),
    )
    parser.add_argument(
        "--only-no-seq",
        action="store_true",
        help=(
            "Retain only reactions catalyzed by enzymes that do not have any associated sequence accession."
        ),
    )
    parser.add_argument(
        "--include-multi-networks",
        nargs="?",
        type=int,
        const=0,
        help=(
            "Plot multiple connected components instead of only the largest interconnected network. "
            "Provide an integer to limit the output to the N largest components; omit a value to include all components."
        ),
    )
    parser.add_argument(
        "--show-donor-ellipses",
        action="store_true",
        help="Draw background ellipses highlighting aromatic and aliphatic donors.",
    )
    parser.add_argument(
        "--show-labels",
        nargs="*",
        help=(
            "Draw text labels for compounds on the plot. Optionally supply 'donor' or 'acceptor' to limit the label set "
            "and an optional integer to require at least that many partners before labeling (default: 1). "
            "Examples: --show-labels (labels all nodes), --show-labels donor, --show-labels donor 2. "
            "When 'donor' is selected, the donor heatmap restricts columns to the donors that meet the label threshold."
        ),
    )
    parser.add_argument(
        "--centrality-top",
        nargs="?",
        type=int,
        const=0,
        help=(
            "Report the top N donors and acceptors ranked by unweighted degree centrality (number of unique partners). "
            "Provide a value for the top N or omit the value to list all observed compounds."
        ),
    )
    parser.add_argument(
        "--centrality-output",
        type=Path,
        help=(
            "Optional path to write centrality rankings as a TSV. "
            "If omitted, results are printed to stdout."
        ),
    )
    parser.add_argument(
        "--color-choices",
        type=Path,
        help=(
            "Optional JSON file specifying preferred colors for NPClassifier superclasses "
            "and pathways (e.g., data/reference/color/color_choices.json)."
        ),
    )
    args = parser.parse_args(argv)
    if getattr(args, "only_seq", False) and getattr(args, "only_no_seq", False):
        parser.error("--only-seq and --only-no-seq cannot be used together.")
    is_spring_layout = args.layout_method == "spring"
    if not is_spring_layout:
        spring_only_flags = []
        if args.spring_method is not None:
            spring_only_flags.append("--spring-method")
        if args.spring_k is not None:
            spring_only_flags.append("--spring-k")
        if args.spring_threshold is not None:
            spring_only_flags.append("--spring-threshold")
        if args.spring_scale is not None:
            spring_only_flags.append("--spring-scale")
        if args.spring_center is not None:
            spring_only_flags.append("--spring-center")
        if args.spring_dim is not None:
            spring_only_flags.append("--spring-dim")
        if args.gravity is not None:
            spring_only_flags.append("--gravity")
        if args.layout_weighted:
            spring_only_flags.append("--layout-weighted")
        if args.weight_mode is not None:
            spring_only_flags.append("--weight-mode")
        if spring_only_flags:
            parser.error(
                f"{', '.join(spring_only_flags)} can only be used with --layout-method spring."
            )
    if is_spring_layout and args.spring_method is None:
        args.spring_method = "auto"
    args.spring_threshold = (
        args.spring_threshold if args.spring_threshold is not None else 1e-4
    )
    args.spring_scale = args.spring_scale if args.spring_scale is not None else 1.0
    args.spring_dim = args.spring_dim if args.spring_dim is not None else 2
    args.gravity = args.gravity if args.gravity is not None else 1.0
    if args.weight_mode is None:
        args.weight_mode = "linear"
    args.layout_weighted = bool(args.layout_weighted) and is_spring_layout
    if args.figure_size is None:
        args.figure_size = (12.0, 9.0)
    else:
        args.figure_size = (float(args.figure_size[0]), float(args.figure_size[1]))
    if args.heatmap_size is None:
        args.heatmap_size = (14.0, 8.0)
    else:
        args.heatmap_size = (float(args.heatmap_size[0]), float(args.heatmap_size[1]))
    return args


def main(argv: Iterable[str] = None) -> None:
    args = parse_args(argv)
    database = load_database(args.json_db)
    reactions = database.get("reactions") or {}
    if not reactions:
        raise KeyError(f"'reactions' key not found in {args.json_db}")
    enzymes = database.get("enzymes") or {}
    compounds = database.get("compounds") or {}
    alias_to_superclass, alias_to_primary = extract_superclass_lookup(compounds)
    donor_traits = extract_donor_traits(compounds)
    reaction_dois = build_reaction_doi_lookup(enzymes)
    sequence_backed = identify_sequence_backed_enzymes(enzymes)
    sequence_missing = set(enzymes.keys()) - sequence_backed
    allowed_enzymes: Optional[Set[str]] = None
    if args.only_seq:
        allowed_enzymes = sequence_backed
    elif args.only_no_seq:
        allowed_enzymes = sequence_missing
    excluded_compounds = set(args.exclude_compound or [])
    custom_colors = load_color_choices(args.color_choices) if args.color_choices else {}
    label_mode: Optional[str] = None
    label_min_degree = 1
    if args.show_labels is not None:
        values = list(args.show_labels)
        if not values:
            label_mode = "all"
        else:
            candidate = values[0].lower()
            if candidate not in {"all", "donor", "acceptor"}:
                raise ValueError(
                    "--show-labels accepts 'donor', 'acceptor', or 'all' as the first value."
                )
            label_mode = candidate
        if len(values) >= 2:
            try:
                label_min_degree = max(1, int(values[1]))
            except ValueError as exc:
                raise ValueError(
                    "--show-labels degree filter must be an integer."
                ) from exc
        if len(values) > 2:
            raise ValueError(
                "--show-labels accepts at most two values: category and optional degree threshold."
            )
    edge_map, donor_acceptors, superclass_members = build_donor_superclass_edges(
        reactions,
        alias_to_superclass,
        alias_to_primary,
        excluded_compounds,
        allowed_enzymes=allowed_enzymes,
        reaction_dois=reaction_dois,
    )
    graph = build_graph(
        edge_map,
        donor_traits,
        donor_acceptors,
        superclass_members,
    )
    filtered = filter_edges_by_weight(graph, args.min_weight, args.max_weight)
    filtered = filter_nodes_by_degree(filtered, args.min_connections, args.max_connections)
    components: List[Set[str]] = []
    component_count = 0
    multi_limit_value = args.include_multi_networks
    multi_flag_used = multi_limit_value is not None
    effective_limit: Optional[int] = None
    if filtered.number_of_nodes() > 0:
        components = list(nx.connected_components(filtered))
        component_count = len(components)

    if components:
        limit = multi_limit_value if multi_flag_used else None
        if limit is not None and limit <= 0:
            limit = None
        effective_limit = limit
        if not multi_flag_used:
            largest_nodes = max(components, key=len)
            filtered = filtered.subgraph(largest_nodes).copy()
        else:
            components_sorted = sorted(components, key=len, reverse=True)
            if limit is not None:
                components_sorted = components_sorted[:limit]
            nodes_to_keep: Set[str] = set()
            for comp in components_sorted:
                nodes_to_keep.update(comp)
            if nodes_to_keep:
                filtered = filtered.subgraph(nodes_to_keep).copy()
    plot_path: Optional[Path] = None
    if args.output_plot:
        plot_graph(
            filtered,
            output_path=args.output_plot,
            layout_method=args.layout_method,
            figure_size=args.figure_size,
            seed=args.seed,
            iterations=args.iterations,
            gravity=args.gravity,
            label_mode=label_mode,
            label_min_degree=label_min_degree,
            spring_method=args.spring_method,
            k=args.spring_k,
            threshold=args.spring_threshold,
            scale=args.spring_scale,
            center=tuple(args.spring_center) if args.spring_center else None,
            dim=args.spring_dim,
            size_mode=args.size_mode,
            weight_mode=args.weight_mode,
            edge_width_mode=args.edge_width_mode,
            use_layout_weights=args.layout_weighted,
            draw_donor_ellipses=args.show_donor_ellipses,
            color_lookup=custom_colors,
            node_size_scale=args.node_size_scale,
        )
        plot_path = args.output_plot
    donor_label_filter: Optional[Set[str]] = None
    if label_mode == "donor":
        min_degree = max(label_min_degree, 1)
        donor_label_filter = {
            node
            for node, data in filtered.nodes(data=True)
            if data.get("type") == "donor" and filtered.degree(node) >= min_degree
        }
    heatmap_path: Optional[Path] = None
    if args.heatmap_output:
        plot_donor_acceptor_heatmap(
            filtered,
            output_path=args.heatmap_output,
            figure_size=args.heatmap_size,
            donor_filter=donor_label_filter,
        )
        heatmap_path = args.heatmap_output
    if args.edge_tsv:
        write_edge_table(filtered, args.edge_tsv)
    centrality_path: Optional[Path] = None
    if args.centrality_top is not None or args.centrality_output:
        summarize_centrality(
            filtered,
            args.centrality_top,
            args.centrality_output,
        )
        centrality_path = args.centrality_output
    plotted_components = (
        nx.number_connected_components(filtered)
        if filtered.number_of_nodes() > 0
        else 0
    )
    total_components = component_count if component_count else plotted_components

    summary = (
        f"Processed network ({filtered.number_of_nodes()} nodes, {filtered.number_of_edges()} edges)"
    )
    summary += f"; layout: {args.layout_method}"
    if not multi_flag_used and total_components > 1:
        summary += f"; components plotted: 1 (largest of {total_components})"
    elif total_components:
        if multi_flag_used and plotted_components < total_components:
            summary += f"; components plotted: {plotted_components} (largest {plotted_components} of {total_components})"
        else:
            summary += f"; components plotted: {plotted_components}"
    if plot_path:
        summary += f"; plot saved to {plot_path}"
    else:
        summary += "; no plot written (use --output-plot to save one)"
    if heatmap_path:
        summary += f"; heatmap saved to {heatmap_path}"
    if args.edge_tsv:
        summary += f"; edge table saved to {args.edge_tsv}"
    if centrality_path:
        summary += f"; centrality table saved to {centrality_path}"
    if args.only_seq:
        summary += "; sequence-backed reactions only"
    if args.only_no_seq:
        summary += "; reactions lacking sequence evidence only"
    print(summary)
    print_connectivity_degrees(filtered)
    if args.edge_tsv:
        print(f"Wrote edge table to {args.edge_tsv}")


if __name__ == "__main__":
    main()
