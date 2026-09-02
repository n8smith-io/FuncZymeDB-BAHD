#!/usr/bin/env python3
"""
features.py

Embedding cache I/O, the layer selector, and the feature-set registry.

The layer cache stores **all layers, mean-pooled**: an array of shape
``(n_enzymes, n_layers, d)`` per PLM. This is cheap because
``LogitsConfig(return_mean_hidden_states=True)`` returns ``(n_layers, d)``
already pooled from a single forward pass -- the 334 characterized enzymes at
ESMC-600M is 334 x 37 x 1152 float32, about 57 MB. There is no per-residue
tensor to store, so the all-layer cache covers the characterized set and the
full proteome set gets a single pass at the selected layer afterwards.

:class:`LayerSelector` is pipeline step 0 so a config can pin one representation
before fold-local scaling and fitting.  ``layer__layer`` must not contain more
than one value in a search grid: choosing depth independently for every label
node and fold is too noisy to define a representative model.

The reference notebook (code/ml/reference/esmc_layer_sweep.ipynb) selects the
layer with a plain StratifiedKFold on the same folds it reports. Take its
embedding call; do not take its evaluation loop.
"""

from __future__ import annotations

import json
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence, Tuple

import numpy as np
from sklearn.base import BaseEstimator, TransformerMixin

REPO_ROOT = Path(__file__).resolve().parents[2]
DEFAULT_CACHE_DIR = REPO_ROOT / "data" / "ml" / "embeddings"


class LayerSelector(BaseEstimator, TransformerMixin):
    """Select one layer from a ``(n, n_layers, d)`` stack, as a pipeline step.

    Accepts 2D input unchanged so that feature sets with no layer axis (structure
    embeddings, concatenations, synthetic test features) run through the same
    pipeline without a special case.

    Parameters
    ----------
    layer : int | sequence of int
        Index into the layer axis. Negative indices count from the last layer,
        so ``-1`` is the final layer -- which the sweep exists to challenge.

        A sequence selects several layers and concatenates them along the
        feature axis, in the order given: ``[33, 34, 35]`` yields ``3 * d``
        columns. This is a representation choice, not a search -- the whole
        stack is handed to the classifier, which then has to spend its
        regularisation budget on 3x the columns at the same n=337. Treat it as
        an exploratory arm and read it against the single-layer profile.
    """

    def __init__(self, layer=-1):
        self.layer = layer

    def _indices(self, n_layers: int) -> List[int]:
        raw = self.layer if isinstance(self.layer, (list, tuple)) else [self.layer]
        out: List[int] = []
        for value in raw:
            index = int(value)
            if not -n_layers <= index < n_layers:
                raise ValueError(
                    f"layer={index} out of range for {n_layers} layers."
                )
            out.append(index % n_layers)
        if len(set(out)) != len(out):
            raise ValueError(f"layer={self.layer!r} repeats a layer index.")
        return out

    def fit(self, X, y=None):  # noqa: D102 - sklearn contract
        X = np.asarray(X)
        if X.ndim == 3:
            self._indices(X.shape[1])
        self.n_features_in_ = X.shape[-1]
        return self

    def transform(self, X):  # noqa: D102 - sklearn contract
        X = np.asarray(X)
        if X.ndim == 2:
            return X
        if X.ndim != 3:
            raise ValueError(f"Expected 2D or 3D input, got shape {X.shape}.")
        indices = self._indices(X.shape[1])
        if len(indices) == 1:
            return X[:, indices[0], :]
        return np.concatenate([X[:, i, :] for i in indices], axis=1)


@dataclass
class EmbeddingCache:
    """All-layer mean-pooled embeddings for one PLM, keyed by enzyme id."""

    plm: str
    ids: List[str]
    array: np.ndarray  # (n, n_layers, d) or (n, d)
    metadata: Dict[str, Any] = field(default_factory=dict)

    def __post_init__(self) -> None:
        if self.array.shape[0] != len(self.ids):
            raise ValueError("Embedding rows do not match id count.")
        self._index = {eid: i for i, eid in enumerate(self.ids)}

    @property
    def n_layers(self) -> int:
        return int(self.array.shape[1]) if self.array.ndim == 3 else 1

    @property
    def dim(self) -> int:
        return int(self.array.shape[-1])

    def matrix_for(self, enzyme_ids: Sequence[str]) -> np.ndarray:
        """Rows in the caller's order. Missing ids are an error, not a silent drop."""
        missing = [eid for eid in enzyme_ids if eid not in self._index]
        if missing:
            raise KeyError(
                f"{len(missing)} enzyme(s) absent from the {self.plm} cache, "
                f"e.g. {missing[:5]}. Regenerate the cache for this sequence set."
            )
        rows = [self._index[eid] for eid in enzyme_ids]
        return self.array[rows]

    def save(self, path: Path | str) -> Path:
        path = Path(path)
        path.parent.mkdir(parents=True, exist_ok=True)
        np.savez_compressed(
            path,
            array=self.array,
            ids=np.asarray(self.ids, dtype=object),
            plm=self.plm,
            metadata=json.dumps(self.metadata),
        )
        return path

    @classmethod
    def load(cls, path: Path | str) -> "EmbeddingCache":
        with np.load(path, allow_pickle=True) as payload:
            return cls(
                plm=str(payload["plm"]),
                ids=[str(x) for x in payload["ids"]],
                array=payload["array"],
                metadata=json.loads(str(payload["metadata"])),
            )

    def provenance(self) -> Dict[str, Any]:
        return {
            "plm": self.plm,
            "n_sequences": len(self.ids),
            "n_layers": self.n_layers,
            "dim": self.dim,
            **self.metadata,
        }


@dataclass
class FeatureSet:
    """A named feature matrix plus how it was built."""

    name: str
    X: np.ndarray
    provenance: Dict[str, Any] = field(default_factory=dict)

    @property
    def has_layer_axis(self) -> bool:
        return self.X.ndim == 3

    @property
    def n_layers(self) -> int:
        return int(self.X.shape[1]) if self.has_layer_axis else 1


class FeatureRegistry:
    """Feature sets keyed by ``(plm, pooling, feature_type)``.

    Registered as a config field so ESMC-6B vs ESMC-600M is a config diff rather
    than a separate script (spec F3). The structural feature path plugs in here
    behind the same interface once the structure decision point resolves.
    """

    def __init__(self) -> None:
        self._builders: Dict[str, Any] = {}

    def register(self, name: str, builder) -> None:
        if name in self._builders:
            raise ValueError(f"Feature set {name!r} is already registered.")
        self._builders[name] = builder

    def available(self) -> List[str]:
        return sorted(self._builders)

    def build(self, name: str, enzyme_ids: Sequence[str], **kwargs) -> FeatureSet:
        if name not in self._builders:
            raise KeyError(
                f"Unknown feature set {name!r}. Registered: {self.available()}"
            )
        return self._builders[name](enzyme_ids, **kwargs)


REGISTRY = FeatureRegistry()


def _cache_builder(cache_path: Path | str, plm: str):
    def build(enzyme_ids: Sequence[str], **_: Any) -> FeatureSet:
        cache = EmbeddingCache.load(cache_path)
        return FeatureSet(
            name=plm,
            X=cache.matrix_for(enzyme_ids),
            provenance={"cache_path": str(cache_path), **cache.provenance()},
        )

    return build


def register_cache(name: str, cache_path: Path | str, plm: Optional[str] = None) -> None:
    """Register an on-disk all-layer cache as a named feature set."""
    REGISTRY.register(name, _cache_builder(cache_path, plm or name))


def concat_features(sets: Sequence[FeatureSet], name: str) -> FeatureSet:
    """Concatenate feature sets on the feature axis.

    Layer-axis sets are reduced to their final layer first; concatenating two
    layer stacks would make ``layer`` mean two different things at once.
    """
    parts: List[np.ndarray] = []
    provenance: Dict[str, Any] = {"components": []}
    for fs in sets:
        X = fs.X[:, -1, :] if fs.has_layer_axis else fs.X
        parts.append(np.asarray(X, dtype=np.float32))
        provenance["components"].append({"name": fs.name, **fs.provenance})
    return FeatureSet(
        name=name, X=np.concatenate(parts, axis=1), provenance=provenance
    )


def feature_set_from_config(
    config: Dict[str, Any], enzyme_ids: Sequence[str]
) -> FeatureSet:
    """Load one cache or a predeclared concatenation from a feature config.

    A single cache retains its layer axis so layer choice can remain inside the
    evaluation pipeline.  Fusion is different: its components may have
    incompatible layer axes, so every 3-D component must declare the layer to
    use.  Requiring that declaration prevents a future structural comparison
    from silently receiving the final ESMC layer merely because it was the old
    default.

    Supported forms::

        features:
          name: esmc-600m
          cache: data/ml/embeddings/esmc_600m_all_layers.npz

        features:
          name: esmc-structure-fusion
          components:
            - name: esmc-600m-layer35
              cache: data/ml/embeddings/esmc_600m_all_layers.npz
              layer: 35
            - name: esm3-structure-conditioned
              cache: data/ml/embeddings/esm3_structure_conditioned.npz
    """
    name = str(config.get("name") or "features")
    components = config.get("components")
    cache_path = config.get("cache")

    if cache_path and components:
        raise ValueError("features.cache and features.components are mutually exclusive.")
    if not components:
        if not cache_path:
            raise ValueError("features.cache or features.components is required.")
        cache = EmbeddingCache.load(cache_path)
        return FeatureSet(
            name=name if name != "features" else cache.plm,
            X=cache.matrix_for(enzyme_ids),
            provenance={"cache_path": str(cache_path), **cache.provenance()},
        )
    if not isinstance(components, list) or len(components) < 2:
        raise ValueError("features.components must contain at least two components.")

    loaded: List[FeatureSet] = []
    for index, component in enumerate(components):
        if not isinstance(component, dict) or not component.get("cache"):
            raise ValueError(f"features.components[{index}] requires a cache path.")
        cache = EmbeddingCache.load(component["cache"])
        X = cache.matrix_for(enzyme_ids)
        layer = component.get("layer")
        if X.ndim == 3:
            if layer is None:
                raise ValueError(
                    f"features.components[{index}] ({component.get('name', cache.plm)!r}) "
                    "has a layer axis; declare its layer explicitly for fusion."
                )
            selector = LayerSelector(layer=int(layer)).fit(X)
            X = selector.transform(X)
        elif layer is not None:
            raise ValueError(
                f"features.components[{index}] declares layer={layer}, but its "
                f"cache has shape {X.shape} and no layer axis."
            )
        loaded.append(
            FeatureSet(
                name=str(component.get("name") or cache.plm),
                X=X,
                provenance={
                    "cache_path": str(component["cache"]),
                    "selected_layer": int(layer) if layer is not None else None,
                    **cache.provenance(),
                },
            )
        )
    return concat_features(loaded, name=name)


__all__ = [
    "DEFAULT_CACHE_DIR",
    "EmbeddingCache",
    "FeatureRegistry",
    "FeatureSet",
    "LayerSelector",
    "REGISTRY",
    "concat_features",
    "feature_set_from_config",
    "register_cache",
]
