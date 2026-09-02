#!/usr/bin/env python3
"""
plot_function_logits_from_cache.py

Generate interpretation figures from cached function logits using the v12 run
layout. By default this script writes a global argmax-token histogram for the
selected function-logit variant. If an enzyme ID is provided, the output figure
adds a side-by-side panel showing the residue-by-residue flattened softmax-logit
heatmap for that enzyme.

Usage examples:
    python code/viz/plot_function_logits_from_cache.py \
        --run_dir data/ml/results/v12/20260307_185909

    python code/viz/plot_function_logits_from_cache.py \
        --run_dir data/ml/results/v12/20260307_185909 \
        --enz_logits_heatmap Atha_HCT_BAB10316.1
"""

from __future__ import annotations

import argparse
import json
import os
import textwrap
from pathlib import Path
from typing import Any, Dict, Sequence

import matplotlib.pyplot as plt
import numpy as np
import torch
from mpl_toolkits.axes_grid1 import make_axes_locatable


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Plot argmax summaries from cached function logits for a v12 run."
    )
    parser.add_argument(
        "--run_dir",
        default=None,
        help=(
            "Path to a v12 run directory (e.g. data/ml/results/v12/<run_name>). "
            "If omitted, the latest run under data/ml/results/v12 is used."
        ),
    )
    parser.add_argument(
        "--metrics_json",
        default=None,
        help=(
            "Path to metrics_v12_*.json. If omitted, auto-select latest under "
            "<run_dir>/results/run_*/metrics_v12_*.json."
        ),
    )
    parser.add_argument(
        "--cache_file",
        default=None,
        help=(
            "Override cache file path. If omitted, use metrics paths.func_logit_cache, "
            "then fallback to data/ml/cache_func_logits.pt."
        ),
    )
    parser.add_argument(
        "--variant",
        default=None,
        help=(
            "Function-logit variant key or alias to use from cache function_logits_by_variant. "
            "Default: metrics config.primary_variant, else first available variant."
        ),
    )
    parser.add_argument(
        "--results_dir",
        default=None,
        help=(
            "Destination folder for figures. "
            "Default: <run_dir>/results/_from_cache."
        ),
    )
    parser.add_argument(
        "--histogram_output",
        default=None,
        help="Optional explicit output path for the global argmax histogram PDF.",
    )
    parser.add_argument(
        "--enz_logits_heatmap",
        default=None,
        help=(
            "Optional FASTA ID. If provided, write a side-by-side figure with the "
            "global histogram plus a flattened softmax-logit heatmap for that enzyme."
        ),
    )
    parser.add_argument(
        "--heatmap_output",
        default=None,
        help="Optional explicit output path for a standalone enzyme heatmap PDF.",
    )
    return parser.parse_args()


def _infer_run_dir_from_metrics(metrics_path: Path) -> Path | None:
    parts = metrics_path.parts
    if len(parts) >= 4 and parts[-2].startswith("run_") and parts[-3] == "results":
        return metrics_path.parent.parent.parent
    return None


def _find_latest_run_dir(base_dir: Path) -> Path | None:
    if not base_dir.is_dir():
        return None
    candidates = [path for path in base_dir.iterdir() if path.is_dir()]
    if not candidates:
        return None
    return sorted(candidates, key=lambda path: path.name)[-1]


def _find_latest_metrics_json(run_dir: Path) -> Path | None:
    candidates = sorted((run_dir / "results").glob("run_*/metrics_v12_*.json"))
    if not candidates:
        return None
    return max(candidates, key=lambda path: path.stat().st_mtime)


def _load_json(path: Path) -> Dict[str, Any]:
    with path.open("r", encoding="utf-8") as handle:
        return json.load(handle)


def resolve_runtime_paths(args: argparse.Namespace) -> Dict[str, Any]:
    metrics_path = Path(args.metrics_json).resolve() if args.metrics_json else None
    run_dir = Path(args.run_dir).resolve() if args.run_dir else None

    if metrics_path is not None:
        if not metrics_path.is_file():
            raise FileNotFoundError(f"metrics_json not found: {metrics_path}")
        if run_dir is None:
            inferred = _infer_run_dir_from_metrics(metrics_path)
            if inferred is not None:
                run_dir = inferred.resolve()

    if run_dir is None:
        run_dir = _find_latest_run_dir(Path("data/ml/results/v12").resolve())
        if run_dir is None:
            raise FileNotFoundError(
                "Could not resolve run directory. Provide --run_dir or --metrics_json."
            )
    if not run_dir.is_dir():
        raise FileNotFoundError(f"Run directory not found: {run_dir}")

    if metrics_path is None:
        metrics_path = _find_latest_metrics_json(run_dir)
        if metrics_path is None:
            raise FileNotFoundError(
                f"No metrics_v12_*.json found under {run_dir / 'results' / 'run_*'}"
            )

    metrics_payload = _load_json(metrics_path)
    metrics_paths = metrics_payload.get("paths", {}) if isinstance(metrics_payload, dict) else {}
    metrics_config = metrics_payload.get("config", {}) if isinstance(metrics_payload, dict) else {}

    cache_file = Path(
        args.cache_file
        or metrics_paths.get("func_logit_cache")
        or "data/ml/cache_func_logits.pt"
    ).resolve()
    results_dir = Path(args.results_dir or (run_dir / "results" / "_from_cache")).resolve()

    return {
        "run_dir": run_dir,
        "metrics_json": metrics_path,
        "metrics_payload": metrics_payload,
        "metrics_config": metrics_config,
        "cache_file": cache_file,
        "results_dir": results_dir,
    }


def load_cache(cache_file: Path) -> Dict[str, Any]:
    if not cache_file.is_file():
        raise FileNotFoundError(f"Cache file not found: {cache_file}")
    cache = torch.load(cache_file, map_location="cpu")
    required = {"fasta_ids"}
    missing = required - set(cache.keys())
    if missing:
        raise KeyError(f"Cache at {cache_file} is missing keys: {sorted(missing)}")
    return cache


def resolve_function_logits(
    cache: Dict[str, Any],
    preferred_variant: str | None = None,
) -> tuple[Sequence[Any], str]:
    if "function_logits" in cache:
        return cache["function_logits"], "function_logits"

    by_variant = cache.get("function_logits_by_variant")
    if not isinstance(by_variant, dict) or not by_variant:
        raise KeyError("Cache is missing both 'function_logits' and non-empty 'function_logits_by_variant'.")

    aliases = cache.get("function_logit_variant_aliases") or {}
    candidate = preferred_variant
    if candidate and candidate in aliases:
        candidate = aliases[candidate]
    if candidate and candidate in by_variant:
        return by_variant[candidate], candidate

    first_key = sorted(by_variant.keys())[0]
    if preferred_variant:
        print(
            "[INFO] Requested variant not found in cache: "
            f"{preferred_variant}. Falling back to {first_key}."
        )
    else:
        print(f"[INFO] No variant specified; using cache variant: {first_key}")
    return by_variant[first_key], first_key


def normalize_logits(tensor: Any) -> torch.Tensor:
    data = torch.as_tensor(tensor).detach().cpu().float()
    while data.dim() > 3 and data.shape[0] == 1:
        data = data.squeeze(0)
    if data.dim() != 3:
        raise ValueError(
            "Expected logits tensor with shape (residues, tokens, embedding_dim) "
            f"after squeezing, but received shape {tuple(data.shape)}"
        )
    return data


def compute_global_argmax_stats(
    logits_list: Sequence[Any],
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    counts: torch.Tensor | None = None
    slot_sums: torch.Tensor | None = None
    slot_counts_by_token: torch.Tensor | None = None
    expected_dim: int | None = None
    expected_slots: int | None = None

    for tensor in logits_list:
        logits = normalize_logits(tensor)
        probs = torch.softmax(logits, dim=-1)
        argmax_grid = torch.argmax(probs, dim=-1).to(torch.long)
        argmax_indices = argmax_grid.reshape(-1)
        slot_ids = torch.arange(logits.shape[1], dtype=torch.long).unsqueeze(0).expand(logits.shape[0], -1)
        slot_ids = slot_ids.reshape(-1)
        embedding_dim = logits.shape[-1]
        num_slots = logits.shape[1]

        if counts is None:
            counts = torch.zeros(embedding_dim, dtype=torch.long)
            slot_sums = torch.zeros(embedding_dim, dtype=torch.float32)
            slot_counts_by_token = torch.zeros((embedding_dim, num_slots), dtype=torch.long)
            expected_dim = embedding_dim
            expected_slots = num_slots
        elif embedding_dim != expected_dim:
            raise ValueError(
                f"Embedding dimension mismatch: expected {expected_dim}, got {embedding_dim}"
            )
        elif expected_slots != num_slots:
            raise ValueError(
                f"Token-slot mismatch: expected {expected_slots}, got {num_slots}"
            )

        counts += torch.bincount(argmax_indices, minlength=embedding_dim)
        slot_sums += torch.bincount(
            argmax_indices,
            weights=slot_ids.to(torch.float32),
            minlength=embedding_dim,
        )
        for slot_idx in range(num_slots):
            slot_counts_by_token[:, slot_idx] += torch.bincount(
                argmax_grid[:, slot_idx], minlength=embedding_dim
            )

    if counts is None or slot_sums is None or slot_counts_by_token is None:
        raise RuntimeError("No function logits were found for the selected variant.")
    return counts, slot_sums, slot_counts_by_token


def compute_token_contributor_ids(
    logits_list: Sequence[Any],
    fasta_ids: Sequence[Any],
    target_tokens: Sequence[int],
) -> dict[int, list[str]]:
    target_set = {int(token) for token in target_tokens}
    contributors: dict[int, list[str]] = {int(token): [] for token in target_set}
    if not target_set:
        return contributors

    for fasta_id, tensor in zip(fasta_ids, logits_list):
        logits = normalize_logits(tensor)
        probs = torch.softmax(logits, dim=-1)
        argmax_tokens = torch.unique(torch.argmax(probs, dim=-1)).detach().cpu().numpy().tolist()
        present = target_set.intersection(int(token) for token in argmax_tokens)
        if not present:
            continue
        fasta_str = str(fasta_id)
        for token in sorted(present):
            contributors[token].append(fasta_str)
    return contributors


def compute_centered_residue_positions_for_token(
    logits_list: Sequence[Any],
    token_value: int = 3,
) -> np.ndarray:
    centered_positions: list[np.ndarray] = []

    for tensor in logits_list:
        logits = normalize_logits(tensor)
        probs = torch.softmax(logits, dim=-1)
        argmax_grid = torch.argmax(probs, dim=-1).to(torch.long)
        hit_rows = torch.nonzero(argmax_grid == int(token_value), as_tuple=False)
        if hit_rows.numel() == 0:
            continue

        residue_indices = hit_rows[:, 0]
        residues = int(logits.shape[0])
        split_idx = (residues + 1) // 2  # Tie goes to beginning half.
        centered = torch.where(
            residue_indices < split_idx,
            residue_indices,
            residue_indices - residues,
        )
        centered_positions.append(centered.detach().cpu().numpy().astype(np.int32, copy=False))

    if not centered_positions:
        return np.array([], dtype=np.int32)
    return np.concatenate(centered_positions, axis=0)


def compute_histogram_colors(counts: torch.Tensor, slot_sums: torch.Tensor) -> tuple[np.ndarray, np.ndarray]:
    counts_np = counts.detach().cpu().numpy().astype(float)
    slot_sums_np = slot_sums.detach().cpu().numpy()
    mean_slots = np.divide(
        slot_sums_np,
        counts_np,
        out=np.zeros_like(slot_sums_np, dtype=float),
        where=counts_np > 0,
    )
    cmap = plt.cm.plasma
    norm = plt.Normalize(vmin=0.0, vmax=7.0)
    colors = cmap(norm(mean_slots))
    colors[counts_np <= 0, 3] = 0.15
    return mean_slots, colors


def add_token_bucket_panels(
    fig: plt.Figure,
    parent_spec: Any,
    flattened: np.ndarray,
    title: str,
) -> tuple[list[Any], Any]:
    residues, flat_dim = flattened.shape
    vmin = float(np.min(flattened))
    vmax = float(np.max(flattened))
    if vmin == vmax:
        vmax = vmin + 1.0

    subgrid = parent_spec.subgridspec(8, 1, hspace=0.34)
    axes = []
    image = None
    residue_ticks = np.linspace(0, residues - 1, num=min(10, residues), dtype=int)

    for slot_idx in range(8):
        ax = fig.add_subplot(subgrid[slot_idx, 0], sharex=axes[0] if axes else None)
        start = slot_idx * 260
        end = start + 259
        slot_heatmap = flattened[:, start : start + 260].T
        image = ax.imshow(
            slot_heatmap,
            aspect="auto",
            interpolation="nearest",
            cmap="plasma",
            vmin=vmin,
            vmax=vmax,
        )
        # Add substantial vertical breathing room inside each slot panel.
        ax.set_ylim(259.5 + 30.0, -0.5 - 30.0)
        ax.set_yticks([0, 259])
        ax.set_yticklabels([str(start), str(end)], fontsize=7)
        ax.tick_params(axis="y", length=0)

        if slot_idx == 0:
            ax.set_title(title)

        if slot_idx < 7:
            ax.tick_params(axis="x", labelbottom=False)
        else:
            ax.set_xticks(residue_ticks)
            ax.set_xticklabels([str(int(i)) for i in residue_ticks], fontsize=8)
            ax.set_xlabel("Residue")

        for spine in ax.spines.values():
            spine.set_visible(False)

        ax.text(
            1.003,
            0.5,
            f"slot {slot_idx}",
            transform=ax.transAxes,
            ha="left",
            va="center",
            fontsize=7,
            color="#333333",
        )
        axes.append(ax)

    axes[3].set_ylabel("Flattened Vector Index")
    return axes, image


def add_token_origin_density_panel(
    fig: plt.Figure,
    parent_spec: Any,
    centered_positions: np.ndarray,
) -> Any:
    ax = fig.add_subplot(parent_spec)

    if centered_positions.size == 0:
        ax.text(
            0.5,
            0.5,
            "No argmax observations for token [3].",
            transform=ax.transAxes,
            ha="center",
            va="center",
            fontsize=10,
            color="#333333",
        )
        ax.set_xlabel("Centered Residue Index for [3] argmax origin")
        ax.set_ylabel("Density")
        return ax

    centered = centered_positions.astype(np.float64, copy=False)
    min_x = int(np.floor(np.min(centered)))
    max_x = int(np.ceil(np.max(centered)))
    bin_edges = np.arange(min_x - 0.5, max_x + 1.5, 1.0)
    if bin_edges.size < 3:
        bin_edges = np.array([min_x - 0.5, min_x + 0.5], dtype=float)

    hist_density, edges = np.histogram(centered, bins=bin_edges, density=True)
    centers = 0.5 * (edges[:-1] + edges[1:])
    smooth_kernel = np.array([1.0, 2.0, 3.0, 2.0, 1.0], dtype=float)
    smooth_kernel = smooth_kernel / smooth_kernel.sum()
    smooth_density = np.convolve(hist_density, smooth_kernel, mode="same")
    density_max = float(max(np.max(hist_density), np.max(smooth_density), 1e-6))

    ax.fill_between(
        centers,
        smooth_density,
        color="#000000",
        alpha=0.12,
        linewidth=0.0,
        zorder=2,
    )
    ax.plot(
        centers,
        smooth_density,
        color="#000000",
        linewidth=0.85,
        zorder=3,
    )
    ax.axvline(0.0, color="#000000", linestyle=(0, (4, 3)), linewidth=0.8, alpha=0.85, zorder=1)

    rng = np.random.default_rng(0)
    max_swarm_points = 12000
    if centered.size > max_swarm_points:
        sample_idx = rng.choice(centered.size, size=max_swarm_points, replace=False)
        swarm_x = centered[sample_idx]
    else:
        swarm_x = centered
    jitter_x = swarm_x + rng.uniform(-0.24, 0.24, size=swarm_x.size)
    swarm_y = rng.uniform(-0.26 * density_max, -0.015 * density_max, size=swarm_x.size)
    ax.scatter(
        jitter_x,
        swarm_y,
        s=8,
        c="#000000",
        alpha=0.14,
        linewidths=0.0,
        zorder=4,
    )

    ax.set_xlim(min_x - 1.0, max_x + 1.0)
    ax.set_ylim(-0.42 * density_max, density_max * 1.18)
    ax.set_xlabel("Centered Residue Index for [3] argmax origin")
    ax.set_ylabel("Density")
    ax.set_title("Residue Distribution of argmax() = [3]")
    ax.grid(axis="y", alpha=0.2, linewidth=0.5)
    ax.text(
        0.01,
        0.98,
        f"n={centered_positions.size:,} argmax events",
        transform=ax.transAxes,
        ha="left",
        va="top",
        fontsize=9,
        color="#000000",
    )
    return ax


def save_enzyme_heatmap(
    logits_tensor: Any,
    fasta_id: str,
    variant_name: str,
    output_path: Path,
) -> None:
    output_path.parent.mkdir(parents=True, exist_ok=True)
    logits = normalize_logits(logits_tensor)
    flattened = logits.reshape(logits.shape[0], -1).detach().cpu().numpy()
    fig = plt.figure(figsize=(10.0, 12.8), constrained_layout=True)
    gs = fig.add_gridspec(1, 1)
    axes, im = add_token_bucket_panels(
        fig,
        gs[0],
        flattened,
        format_enzyme_logits_title(fasta_id),
    )
    cbar = fig.colorbar(im, ax=axes, pad=0.08)
    cbar.set_label("Raw Logit Value")
    fig.savefig(output_path, dpi=300)
    plt.close(fig)


def find_fasta_index(fasta_ids: Sequence[Any], target_fasta_id: str) -> int:
    target = str(target_fasta_id)
    for idx, fasta_id in enumerate(fasta_ids):
        if str(fasta_id) == target:
            return idx
    raise RuntimeError(f"FASTA ID '{target_fasta_id}' not found in cache.")


def format_enzyme_logits_title(fasta_id: str) -> str:
    if str(fasta_id) == "Atha_HCT_BAB10316.1":
        return r"$\it{A.\ thaliana}$ HCT Function Logits"
    return f"{fasta_id} Function Logits"


def save_histogram_or_combined_figure(
    counts: torch.Tensor,
    slot_sums: torch.Tensor,
    slot_counts_by_token: torch.Tensor,
    variant_name: str,
    num_sequences: int,
    output_path: Path,
    enzyme_logits: Any | None = None,
    enzyme_id: str | None = None,
    token3_centered_positions: np.ndarray | None = None,
    light_point_contributor_caption: str | None = None,
) -> None:
    output_path.parent.mkdir(parents=True, exist_ok=True)
    counts_np = counts.detach().cpu().numpy()
    xs = np.arange(counts.numel())
    mean_slots, colors = compute_histogram_colors(counts, slot_sums)

    if token3_centered_positions is None:
        token3_centered_positions = np.array([], dtype=np.int32)

    if enzyme_logits is None:
        fig = plt.figure(figsize=(9.2, 7.0))
        gs = fig.add_gridspec(
            3,
            1,
            height_ratios=[3.45, 1.9, 1.8],
            hspace=0.42,
        )
        ax_hist = fig.add_subplot(gs[0, 0])
        caption_parent = gs[1, 0]
        token_origin_parent = gs[2, 0]
    else:
        fig = plt.figure(figsize=(10.4, 15.2))
        gs = fig.add_gridspec(
            4,
            1,
            height_ratios=[3.8, 1.9, 1.65, 8.0],
            hspace=0.52,
        )
        ax_hist = fig.add_subplot(gs[0, 0])
        caption_parent = gs[1, 0]
        token_origin_parent = gs[2, 0]
        heatmap_parent = gs[3, 0]

    positive_mask = counts_np > 0
    na_like_token_value = 3
    non_na_mask = positive_mask & (xs != na_like_token_value)
    non_na_xs = xs[non_na_mask]
    non_na_counts = counts_np[non_na_mask]
    non_na_colors = colors[non_na_mask]
    non_na_slots = mean_slots[non_na_mask]

    count_rank_order = np.argsort(-non_na_counts)
    top8_tokens = set(int(non_na_xs[idx]) for idx in count_rank_order[:8])

    ax_hist.scatter(
        non_na_xs,
        non_na_counts,
        s=180,
        c=non_na_colors,
        marker="o",
        edgecolors="#1f1f1f",
        linewidths=0.4,
        zorder=3,
    )

    na_slot_counts = slot_counts_by_token[na_like_token_value].detach().cpu().numpy()
    na_slots = np.where(na_slot_counts > 0)[0]
    na_avg_slot: float | None = None
    if na_slots.size > 0:
        na_counts_raw = na_slot_counts[na_slots].astype(float)
        rank_order = np.argsort(na_counts_raw)  # lowest -> highest
        na_slots = na_slots[rank_order]
        na_counts_sorted = na_counts_raw[rank_order]
        na_avg_slot = float(np.average(na_slots.astype(float), weights=na_counts_sorted))

        # Fan out horizontally with fixed stride starting at true token value 3.
        stride = 0.5
        rank_index = np.arange(na_slots.size, dtype=float)
        na_xs = na_like_token_value + rank_index * stride

        # Use rank-based y positions (bottom -> top) for clearer separation.
        base_y = float(np.mean(na_counts_sorted))
        y_step = max(base_y * 0.06, 40.0)
        centered_rank = rank_index - ((na_slots.size - 1) / 2.0)
        na_ys = np.maximum(0.2, base_y + centered_rank * y_step)
        slot_norm = plt.Normalize(vmin=0.0, vmax=7.0)
        na_colors = plt.cm.plasma(slot_norm(na_slots.astype(float)))
        ax_hist.scatter(
            na_xs,
            na_ys,
            s=90,
            c=na_colors,
            marker="o",
            edgecolors="none",
            linewidths=0.0,
            zorder=3,
        )
        # Highlight only the top auxiliary point with a black outline.
        top_aux_idx = int(np.argmax(na_ys))
        ax_hist.scatter(
            [na_xs[top_aux_idx]],
            [na_ys[top_aux_idx]],
            s=90,
            c=[na_colors[top_aux_idx]],
            marker="o",
            edgecolors="#1f1f1f",
            linewidths=0.8,
            zorder=4,
        )
    else:
        na_xs = np.array([], dtype=float)
        na_ys = np.array([], dtype=float)
        na_slots = np.array([], dtype=int)
    ax_hist.set_yscale("symlog", linthresh=1.0, linscale=1.0, base=10)
    ax_hist.set_xlim(-0.5, counts.numel() - 0.5)
    ax_hist.set_xlabel("Function Token Value")
    ax_hist.set_ylabel(r"Count After $\mathtt{np.argmax()}$ [log10 scale]")
    ax_hist.set_title("Global BAHD Function Logit argmax()")
    ax_caption = fig.add_subplot(caption_parent)
    ax_caption.axis("off")
    caption_lines = ["* [3] auxiliary points are horizontally offset to show all slot-presence points."]
    if light_point_contributor_caption:
        caption_lines.append(light_point_contributor_caption)
    ax_caption.text(
        0.012,
        0.98,
        "\n".join(caption_lines),
        transform=ax_caption.transAxes,
        ha="left",
        va="top",
        fontsize=8,
        color="#000000",
    )

    xticks = [0] + [tick - 1 for tick in range(32, counts.numel() + 1, 32)]
    if xticks:
        ax_hist.set_xticks(xticks)
        ax_hist.set_xticklabels([str(tick) for tick in xticks])
        minor_xticks = [(left + right) / 2.0 for left, right in zip(xticks[:-1], xticks[1:])]
        ax_hist.set_xticks(minor_xticks, minor=True)
    ax_hist.tick_params(axis="x", which="minor", length=3, width=0.8)

    ytick_positions = [0.0] + [1.0 * (10 ** exponent) for exponent in range(-1, 7)]
    ytick_labels = ["0"] + [f"1e{exponent}" for exponent in range(-1, 7)]
    ax_hist.set_yticks(ytick_positions)
    ax_hist.set_yticklabels(ytick_labels)
    ymin = 0.0
    all_plotted_counts = np.concatenate([non_na_counts, na_ys]) if na_ys.size else non_na_counts
    ymax = max(float(np.max(all_plotted_counts)) * 2.0, 2.2e6)
    ax_hist.set_ylim(ymin, ymax)
    ax_hist.axhline(0.0, xmin=0.0, xmax=1.0, color="#444444", linewidth=0.8, alpha=0.7, zorder=1)

    # Optional per-token side overrides for [token] labels: {"left"|"right"}.
    token_label_side_overrides: dict[int, str] = {
        73: "right",
        87: "right",
        69: "right",
        146: "right",
        185: "right",
        198: "right",
    }
    # Optional additional downward offsets for specific [token] labels.
    token_label_downscale_overrides: dict[int, float] = {
        61: 8.0,
        146: 8.0,
    }
    label_bbox = dict(facecolor="white", edgecolor="none", alpha=0.95, boxstyle="square,pad=0.12")

    for x_value, y_value, slot_value in zip(non_na_xs, non_na_counts, non_na_slots):
        token_value = int(x_value)
        if int(x_value) in top8_tokens:
            guide_color = "#636363"
            guide_style = (0, (1, 2.0))
            guide_width = 1.8
        else:
            guide_color = "#bdbdbd"
            guide_style = (0, (1, 1.0))
            guide_width = 1.8
        guide_line = ax_hist.vlines(
            x_value,
            ymin=0.0,
            ymax=y_value,
            colors=guide_color,
            linestyles=guide_style,
            linewidth=guide_width,
            alpha=0.95,
            zorder=1,
        )
        guide_line.set_capstyle("round")
        side = token_label_side_overrides.get(token_value, "left").lower()
        if side == "right":
            value_label_x = x_value + 1.6
            label_ha = "left"
        else:
            value_label_x = x_value - 1.6
            label_ha = "right"
        value_label_y = max(y_value / 2.2, 0.12)
        value_label_y = value_label_y / token_label_downscale_overrides.get(token_value, 1.0)
        ax_hist.text(
            value_label_x,
            value_label_y,
            f"[{token_value}]",
            ha=label_ha,
            va="top",
            fontsize=9,
            color=guide_color,
            rotation=0,
            bbox=label_bbox,
            fontweight="normal",
        )

        label_y = min(y_value * 2.0, ymax / 1.05)
        ax_hist.text(
            x_value,
            label_y,
            f"{slot_value:.3g}",
            ha="center",
            va="bottom",
            fontsize=11,
            color="#111111",
        )

    if na_ys.size > 0:
        # Show one dashed guide at true [3], anchored to a higher aux point.
        dashed_y = float(np.max(na_ys))
        ax_hist.vlines(
            na_like_token_value,
            ymin=0.0,
            ymax=dashed_y,
            colors="#000000",
            linestyles=(0, (10, 6)),
            linewidth=0.8,
            alpha=0.95,
            zorder=1,
        )
        ax_hist.text(
            na_like_token_value + 0.22,
            max(dashed_y / 2.6, 0.12),
            "[3]*",
            ha="left",
            va="top",
            fontsize=9,
            color="#000000",
            bbox=label_bbox,
        )

    if na_ys.size > 0 and na_avg_slot is not None:
        label_x = na_like_token_value + 0.55
        label_y = min(float(np.max(na_ys)) * 1.08, ymax / 1.05)
        # Shift label upward by roughly one marker radius (~5 pt for s=90).
        ax_hist.annotate(
            f"{na_avg_slot:.1f}",
            xy=(label_x, label_y),
            xytext=(0, 5),
            textcoords="offset points",
            ha="left",
            va="bottom",
            fontsize=11,
            color="#111111",
        )
    ax_hist.grid(axis="y", which="major", alpha=0.2, linewidth=0.5)

    color_norm = plt.Normalize(vmin=0.0, vmax=7.0)
    scalar_mappable = plt.cm.ScalarMappable(norm=color_norm, cmap=plt.cm.plasma)
    scalar_mappable.set_array([])
    divider = make_axes_locatable(ax_hist)
    circles_ax = divider.append_axes("right", size="4%", pad=0.44)
    cbar_ax = divider.append_axes("right", size="3%", pad=0.16)
    colorbar = fig.colorbar(scalar_mappable, cax=cbar_ax)
    colorbar.set_label("Mean Token Slot")
    demo_y = np.linspace(0, 70, 8) - 0.5
    demo_colors = plt.cm.plasma(color_norm(np.arange(8)))
    circles_ax.scatter(
        np.full(8, 0.5),
        demo_y,
        s=180,
        c=demo_colors,
        marker="o",
        edgecolors="#1f1f1f",
        linewidths=0.4,
        zorder=3,
    )
    circles_ax.set_xlim(0.0, 1.0)
    circles_ax.set_ylim(-10.0, 76.0)
    circles_ax.set_xticks([])
    circles_ax.set_yticks([])
    for spine in circles_ax.spines.values():
        spine.set_visible(False)

    add_token_origin_density_panel(fig, token_origin_parent, token3_centered_positions)

    if enzyme_logits is not None and enzyme_id is not None:
        logits = normalize_logits(enzyme_logits)
        flattened = logits.reshape(logits.shape[0], -1).detach().cpu().numpy()
        heat_axes, im = add_token_bucket_panels(
            fig,
            heatmap_parent,
            flattened,
            format_enzyme_logits_title(str(enzyme_id)),
        )
        heatmap_cbar = fig.colorbar(im, ax=heat_axes, pad=0.09)
        heatmap_cbar.set_label("Raw Logit Value")

    fig.savefig(output_path, dpi=300)
    plt.close(fig)


def default_histogram_path(results_dir: Path, variant_name: str) -> Path:
    safe_variant = variant_name.replace(os.sep, "_")
    return results_dir / f"argmax_token_histogram_{safe_variant}.pdf"


def default_heatmap_path(results_dir: Path, fasta_id: str, variant_name: str) -> Path:
    safe_variant = variant_name.replace(os.sep, "_")
    safe_fasta = fasta_id.replace(os.sep, "_")
    return results_dir / f"{safe_fasta}_argmax_heatmap_{safe_variant}.pdf"


def main() -> None:
    args = parse_args()
    runtime = resolve_runtime_paths(args)
    cache = load_cache(runtime["cache_file"])

    preferred_variant = args.variant or runtime["metrics_config"].get("primary_variant")
    logits_list, variant_name = resolve_function_logits(cache, preferred_variant)
    fasta_ids = cache["fasta_ids"]

    results_dir = runtime["results_dir"]
    results_dir.mkdir(parents=True, exist_ok=True)

    histogram_output = (
        Path(args.histogram_output).resolve()
        if args.histogram_output
        else default_histogram_path(results_dir, variant_name)
    )
    global_counts, slot_sums, slot_counts_by_token = compute_global_argmax_stats(logits_list)
    token3_centered_positions = compute_centered_residue_positions_for_token(logits_list, token_value=3)
    counts_np = global_counts.detach().cpu().numpy()
    xs = np.arange(global_counts.numel())
    non_na_mask = (counts_np > 0) & (xs != 3)
    non_na_xs = xs[non_na_mask]
    non_na_counts = counts_np[non_na_mask]
    top8_tokens = set(int(non_na_xs[idx]) for idx in np.argsort(-non_na_counts)[:8])
    light_tokens = sorted(int(token) for token in non_na_xs if int(token) not in top8_tokens)
    light_contributors = compute_token_contributor_ids(logits_list, fasta_ids, light_tokens)
    if light_tokens:
        token_chunks = []
        for token in light_tokens:
            ids = light_contributors.get(token, [])
            ids_text = ", ".join(ids) if ids else "none"
            token_chunks.append(
                textwrap.fill(
                    f"[{token}] {ids_text}",
                    width=120,
                    subsequent_indent="    ",
                )
            )
        light_caption = "Light-grey point FASTA IDs:\n" + "\n".join(token_chunks)
    else:
        light_caption = "Light-grey point FASTA IDs: none"

    enzyme_logits = None
    fasta_idx = None
    if args.enz_logits_heatmap:
        fasta_idx = find_fasta_index(fasta_ids, args.enz_logits_heatmap)
        enzyme_logits = logits_list[fasta_idx]

    save_histogram_or_combined_figure(
        global_counts,
        slot_sums,
        slot_counts_by_token,
        variant_name,
        len(logits_list),
        histogram_output,
        enzyme_logits=enzyme_logits,
        enzyme_id=args.enz_logits_heatmap,
        token3_centered_positions=token3_centered_positions,
        light_point_contributor_caption=light_caption,
    )
    print(f"[OK] Wrote figure: {histogram_output}")

    if args.enz_logits_heatmap:
        heatmap_output = (
            Path(args.heatmap_output).resolve()
            if args.heatmap_output
            else default_heatmap_path(results_dir, args.enz_logits_heatmap, variant_name)
        )
        save_enzyme_heatmap(
            enzyme_logits,
            str(args.enz_logits_heatmap),
            variant_name,
            heatmap_output,
        )
        print(f"[OK] Wrote enzyme heatmap: {heatmap_output}")


if __name__ == "__main__":
    main()
