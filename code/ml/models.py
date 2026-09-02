#!/usr/bin/env python3
"""
models.py

Pipeline factory and hyperparameter grids, one registry entry per model family.

Every estimator is a Pipeline of ``[LayerSelector, StandardScaler, clf]``. The
selector keeps a representation fixed while scaling and fitting happen inside
each fold.  Transformer depth is deliberately *not* an inner-CV parameter: one
evaluation config represents one layer (or one declared concatenation).

``class_weight='balanced'`` is deliberately absent and not searchable (spec M4).
Balanced weighting pushes predicted probabilities away from the prior, which
calibration then partially undoes -- the two mechanisms fight. Corrected
conventional Platt is the selected LR deployment's calibration procedure;
non-LR calibration remains a family-specific diagnostic. Reviewer R1 comment 4
names the parameter explicitly as a reason uncalibrated outputs cannot be read
as probabilities. Ranking metrics (AUPR) use direct OOF scores and are
threshold-free and unaffected.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any, Dict, List, Optional, Tuple

import numpy as np
from sklearn.ensemble import RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.neighbors import KNeighborsClassifier
from sklearn.neural_network import MLPClassifier
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.svm import SVC

from features import LayerSelector

DEFAULT_RANDOM_STATE = 0

# Families whose fit is stochastic: report mean +/- sd over seeds, never one run.
# At n ~ 300 and d ~ 1000 a single-seed number is noise, and these families exist
# to justify the logistic-regression choice, which a one-shot result cannot do.
STOCHASTIC_FAMILIES = frozenset({"random_forest", "mlp", "multitask_mlp"})
DEFAULT_SEEDS: Tuple[int, ...] = tuple(range(10))


@dataclass
class ModelSpec:
    """A pipeline plus its search grid."""

    name: str
    pipeline: Pipeline
    param_grid: List[Dict[str, Any]] = field(default_factory=list)
    stochastic: bool = False

    def with_layers(self, n_layers: int) -> "ModelSpec":
        """Validate that an all-layer cache is used at one fixed depth.

        This method used to add ``range(n_layers)`` to every search block.  Since
        :func:`evaluation.evaluate` runs a search per label node and outer fold,
        that selected a different representation for every such cell.  A layer
        is now configuration-level state.  A singleton may remain in a grid so
        ordinary classifier parameters can still be tuned, but a layer search
        is rejected rather than expanded or silently accepted.
        """
        if n_layers <= 1:
            return self
        fixed = self.pipeline.get_params()["layer__layer"]
        declared = []
        for block in self.param_grid:
            if "layer__layer" in block:
                values = block["layer__layer"]
                if not isinstance(values, (list, tuple, np.ndarray)):
                    values = [values]
                if len(values) != 1:
                    raise ValueError(
                        "Transformer layer cannot be searched inside node/fold CV; "
                        "use one fixed layer per evaluation config."
                    )
                representation = values[0]
            else:
                representation = fixed
            # Lists represent a declared concatenation and are still one fixed
            # representation. Tuples make equality unambiguous across blocks.
            if isinstance(representation, (list, tuple, np.ndarray)):
                representation = tuple(representation)
            declared.append(representation)
        if declared and any(value != declared[0] for value in declared[1:]):
            raise ValueError(
                "All search-grid blocks must use the same fixed transformer layer."
            )
        return self


def _pipeline(clf) -> Pipeline:
    return Pipeline(
        steps=[
            ("layer", LayerSelector(layer=-1)),
            ("scaler", StandardScaler()),
            ("clf", clf),
        ]
    )


def logistic(random_state: int = DEFAULT_RANDOM_STATE) -> ModelSpec:
    """L2 logistic regression -- the primary model.

    No class_weight. See the module docstring.
    """
    return ModelSpec(
        name="logistic",
        pipeline=_pipeline(
            LogisticRegression(
                penalty="l2",
                solver="lbfgs",
                max_iter=5000,
                random_state=random_state,
            )
        ),
        param_grid=[{"clf__C": [0.001, 0.01, 0.1, 1.0, 10.0, 100.0]}],
    )


def knn(**_: Any) -> ModelSpec:
    """k-nearest neighbours in embedding space.

    ``weights='distance'`` is not a tuning preference. With uniform weights
    predict_proba is a step function (k=5 gives scores in {0, .2, ..., 1}), which
    makes AUPR tie-dominated and calibration meaningless. An artifactually weak
    baseline is a vulnerability, not a win.
    """
    return ModelSpec(
        name="knn",
        pipeline=_pipeline(KNeighborsClassifier(weights="distance")),
        param_grid=[
            {
                "clf__n_neighbors": [1, 3, 5, 10],
                "clf__metric": ["cosine", "euclidean"],
            }
        ],
    )


def random_forest(random_state: int = DEFAULT_RANDOM_STATE) -> ModelSpec:
    return ModelSpec(
        name="random_forest",
        pipeline=_pipeline(
            RandomForestClassifier(n_estimators=500, random_state=random_state, n_jobs=1)
        ),
        param_grid=[
            {"clf__max_features": ["sqrt", 0.1], "clf__min_samples_leaf": [1, 3]}
        ],
        stochastic=True,
    )


def svm(random_state: int = DEFAULT_RANDOM_STATE) -> ModelSpec:
    return ModelSpec(
        name="svm",
        pipeline=_pipeline(
            SVC(kernel="rbf", probability=True, random_state=random_state)
        ),
        param_grid=[{"clf__C": [0.1, 1.0, 10.0], "clf__gamma": ["scale", "auto"]}],
    )


def mlp(random_state: int = DEFAULT_RANDOM_STATE) -> ModelSpec:
    return ModelSpec(
        name="mlp",
        pipeline=_pipeline(
            MLPClassifier(
                hidden_layer_sizes=(128,),
                max_iter=2000,
                early_stopping=True,
                random_state=random_state,
            )
        ),
        param_grid=[{"clf__alpha": [1e-4, 1e-2, 1.0]}],
        stochastic=True,
    )


def multitask_mlp(random_state: int = DEFAULT_RANDOM_STATE) -> ModelSpec:
    """Shared-trunk MLP evaluated once per task/fold, not once per label.

    ``multitask_mlp.evaluate_multitask`` supplies a two-dimensional multi-label
    target to this ordinary sklearn classifier.  ``MLPClassifier`` then learns
    one common hidden representation and one sigmoid output per label.
    """
    spec = mlp(random_state=random_state)
    spec.name = "multitask_mlp"
    return spec


REGISTRY = {
    "logistic": logistic,
    "knn": knn,
    "random_forest": random_forest,
    "svm": svm,
    "mlp": mlp,
    "multitask_mlp": multitask_mlp,
}


def build_model(name: str, *, random_state: int = DEFAULT_RANDOM_STATE) -> ModelSpec:
    if name not in REGISTRY:
        raise KeyError(
            f"Unknown model family {name!r}. Registered: {sorted(REGISTRY)}"
        )
    return REGISTRY[name](random_state=random_state)


def available() -> List[str]:
    return sorted(REGISTRY)


def assert_no_class_weight(spec: ModelSpec) -> None:
    """Guard the M4 decision so it cannot creep back in through a grid.

    Called by the harness before fitting. The decision is recorded once in
    Methods; this makes it enforceable rather than aspirational.
    """
    clf = spec.pipeline.named_steps.get("clf")
    if getattr(clf, "class_weight", None) is not None:
        raise ValueError(
            f"{spec.name}: class_weight is set to {clf.class_weight!r}. It is dropped "
            "project-wide -- balanced weighting distorts probabilities away from the "
            "prior and fights the calibration step, which is the deliverable."
        )
    for block in spec.param_grid:
        for key in block:
            if "class_weight" in key:
                raise ValueError(
                    f"{spec.name}: {key} appears in the search grid. class_weight is "
                    "not searchable; imbalance is handled by calibration."
                )


__all__ = [
    "DEFAULT_SEEDS",
    "STOCHASTIC_FAMILIES",
    "ModelSpec",
    "assert_no_class_weight",
    "available",
    "build_model",
    "knn",
    "logistic",
    "mlp",
    "multitask_mlp",
    "random_forest",
    "svm",
]
