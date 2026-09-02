#!/usr/bin/env python3
"""Emit the predeclared MLP architecture panel as hashed run configs.

The existing MLP arm is a single architecture -- one hidden layer of 64 ReLU
units -- run at ten seeds on four representations. That measures initialization
stability, which is worth measuring, but the reviewer-request audit records it
as a narrow construction: it is not evidence about MLP *depth*, *width*, or
*activation*, and reviewers 2/3 minor 6 ask for the MLP as a motivation for
choosing logistic regression. A family cannot be ruled out on one architecture.

This script writes that panel. Every config differs from the registered
esmc600m_mlp_loogo.yaml arm in the architecture block and nothing else: same
enzymes, same layer 35, same folds, same optimiser, same ten seeds, same
seed_aggregate selection rule. Generating them rather than hand-writing eight
near-identical files keeps that "and nothing else" true by construction, and the
emitted YAML is committed so each remains an auditable, separately hashed
artifact.

DECLARED BEFORE ANY PANEL RESULT WAS INSPECTED. The panel is a cross of two
depths, two widths and two activations, chosen because they are the three axes
the audit names; it is not a search refined from a first look at the outcome.
The (64,)/relu cell is the already-registered architecture and is emitted here
too, so the panel is a complete factorial rather than seven additions read
against an arm that was declared under different circumstances.

Usage:
    python code/ml/make_mlp_panel_configs.py           # write configs
    python code/ml/make_mlp_panel_configs.py --check   # verify they are current
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path
from typing import Any, Dict, List, Tuple

REPO_ROOT = Path(__file__).resolve().parents[2]
PANEL_DIR = REPO_ROOT / "code" / "ml" / "configs" / "neural" / "panel"

# (depth, width, activation). Depth counts hidden layers.
DEPTHS: Tuple[int, ...] = (1, 2)
WIDTHS: Tuple[int, ...] = (64, 256)
ACTIVATIONS: Tuple[str, ...] = ("relu", "tanh")

SEEDS: Tuple[int, ...] = tuple(range(10))

# Layer 35 of ESMC-600M is the final layer, fixed a priori from the published
# ESMC pipeline. It is deliberately not re-chosen here: this panel varies the
# architecture, and varying the representation at the same time would leave a
# difference nobody could attribute.
REPRESENTATION = {
    "name": "esmc600m-layer35",
    "cache": "data/ml/embeddings/esmc_600m_all_layers.npz",
    "layer": 35,
}


def architecture_label(depth: int, width: int, activation: str) -> str:
    return f"d{depth}_w{width}_{activation}"


def config_for(depth: int, width: int, activation: str) -> Dict[str, Any]:
    hidden = [width] * depth
    return {
        "evaluation": {
            "regime": "lougo_70_pid",
            "role": "candidate",
            "selection_eligible": True,
            # Retained only so generated manifests remain comparable with the
            # pre-amendment registry. This legacy field has no selection or
            # tie-break authority.
            "complexity_tier": 4,
            "selection_unit": "seed_aggregate",
            "required_seeds": list(SEEDS),
            "deployment_seed": 0,
            "development_phase": "mlp_architecture_panel_declared_2026_08_08",
        },
        "data": {
            "db": "data/database/BAHDv8.pfam.og.json",
            "fasta": "data/database/BAHDv8.pfam.fa",
            "og_db": "data/database/BAHDv8.pfam.og.json",
            "holdout": "include",
        },
        "features": {
            "name": f"{REPRESENTATION['name']}-mlp-{architecture_label(depth, width, activation)}",
            "cache": REPRESENTATION["cache"],
        },
        "splits": {
            "grouping": "cluster+orthogroup",
            "min_seq_id": 0.70,
            "max_component_fraction": 0.5,
            "scheme": "leave_one_group_out",
            "min_positive_groups": 2,
            "min_negative_groups": 2,
            "require_complete_predictions": True,
        },
        "reporting": {
            "co_primary_levels": ["class", "superclass"],
            "secondary_levels": ["pathway"],
            "k_values": [1, 3],
            "group_bootstrap_replicates": 2000,
            "bootstrap_alpha": 0.05,
            "bootstrap_seed": 0,
        },
        "model": {
            "family": "mlp",
            "n_jobs": 40,
            "params": {
                "layer__layer": REPRESENTATION["layer"],
                "clf__hidden_layer_sizes": hidden,
                "clf__activation": activation,
                "clf__solver": "adam",
                # Optimiser settings are held at the registered arm's values so
                # the panel is a clean architecture cross. Tuning alpha or the
                # learning rate per architecture would make each cell a small
                # search and the cells no longer comparable.
                "clf__alpha": 0.01,
                "clf__learning_rate_init": 0.001,
                "clf__batch_size": 32,
                "clf__max_iter": 500,
                "clf__early_stopping": False,
                "clf__n_iter_no_change": 20,
            },
        },
    }


HEADER = """\
# GENERATED by code/ml/make_mlp_panel_configs.py -- do not edit by hand.
#
# MLP architecture panel cell: {depth} hidden layer(s) of {width} {activation}
# units, on ESMC-600M layer 35. Identical to every other cell and to the
# registered esmc600m_mlp_loogo.yaml arm except for the architecture.
#
# Stochastic: run through run_seeded_baselines.py over the ten declared seeds.
# A single seed is not a result and is not eligible for promotion.
"""


def render(depth: int, width: int, activation: str) -> str:
    import yaml

    body = yaml.safe_dump(
        config_for(depth, width, activation), sort_keys=False, default_flow_style=False
    )
    return HEADER.format(depth=depth, width=width, activation=activation) + "\n" + body


def panel_cells() -> List[Tuple[int, int, str]]:
    return [
        (depth, width, activation)
        for depth in DEPTHS
        for width in WIDTHS
        for activation in ACTIVATIONS
    ]


def panel_config_paths() -> List[Path]:
    return [
        PANEL_DIR / f"mlp_{architecture_label(*cell)}_esmc600m_loogo.yaml"
        for cell in panel_cells()
    ]


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--check",
        action="store_true",
        help="exit nonzero if any committed config differs from the generator",
    )
    args = parser.parse_args()

    PANEL_DIR.mkdir(parents=True, exist_ok=True)
    stale: List[str] = []
    for cell, path in zip(panel_cells(), panel_config_paths()):
        text = render(*cell)
        if args.check:
            current = path.read_text(encoding="utf-8") if path.is_file() else ""
            if current != text:
                stale.append(str(path.relative_to(REPO_ROOT)))
        else:
            path.write_text(text, encoding="utf-8")
            print(f"wrote {path.relative_to(REPO_ROOT)}")

    if args.check:
        if stale:
            print("stale or missing generated configs:", *stale, sep="\n  ")
            return 1
        print(f"{len(panel_config_paths())} panel configs are current")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
