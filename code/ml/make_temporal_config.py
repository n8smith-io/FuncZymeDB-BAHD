#!/usr/bin/env python3
"""Generate the final temporal supplement from the selected LOUGO@70 config.

The temporal test is not another model-selection arm. This utility copies the
selected method's data representation, estimator, hyperparameters, and
reporting contract, changes only the temporal partition mode, and records the
source configuration hash. The selected method may be a learned candidate or
a config-backed baseline. The generated file can then be passed to
``code/ml/run.py evaluate`` after model selection is closed.
"""

from __future__ import annotations

import argparse
import copy
from pathlib import Path
from typing import Any, Dict

import yaml

from provenance import config_hash
from run import load_config, validate_evaluation_contract


def temporal_config_from_selected(
    selected: Dict[str, Any], selected_path: Path | str
) -> Dict[str, Any]:
    """Return a locked supplemental config derived from a LOUGO method."""

    contract = validate_evaluation_contract(selected)
    if not contract["selection_eligible"]:
        raise ValueError(
            "The source config is not a selection-eligible LOUGO method."
        )

    generated = copy.deepcopy(selected)
    generated.setdefault("data", {})["holdout"] = "exclude"
    if contract.get("selection_unit") == "seed_aggregate":
        # Select the architecture from the aggregate, never the luckiest seed.
        # Deployment and temporal testing use the seed declared before results.
        generated.setdefault("model", {})["random_state"] = int(
            contract["deployment_seed"]
        )
    generated["evaluation"] = {
        "regime": "temporal_holdout",
        "role": "final_supplement",
        "selection_eligible": False,
        "run_after_model_selection": True,
        "source_regime": "lougo_70_pid",
        "selected_method_config": str(selected_path),
        "selected_method_config_hash": config_hash(selected),
        "selected_method_selection_unit": contract["selection_unit"],
        "deployment_seed": generated.get("model", {}).get("random_state"),
        "interpretation": (
            "Final traditional temporal train-test check; supplementary or "
            "reviewer-only and never used to select or retune FuncPred-AI."
        ),
    }
    # Validate the generated contract before it is allowed onto disk.
    validate_evaluation_contract(generated)
    return generated


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--selected-config", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument(
        "--force", action="store_true", help="replace an existing generated config"
    )
    args = parser.parse_args()

    if args.out.exists() and not args.force:
        raise SystemExit(f"Refusing to replace {args.out}; pass --force explicitly.")
    selected = load_config(args.selected_config)
    generated = temporal_config_from_selected(selected, args.selected_config)
    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(
        yaml.safe_dump(generated, sort_keys=False, allow_unicode=True),
        encoding="utf-8",
    )
    print(f"wrote locked temporal supplement config: {args.out}")
    print(
        "source LOUGO config hash: "
        f"{generated['evaluation']['selected_method_config_hash']}"
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
