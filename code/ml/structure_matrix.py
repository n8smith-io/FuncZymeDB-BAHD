"""Single registry for the active structure-conditioned comparison matrix.

Keep execution scripts and post-processing on these paths. The older ESM3
sequence-only and cross-model fusion configurations are retained as development
sensitivities, not selection arms.
"""

from __future__ import annotations

from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parents[2]
CONFIG_ROOT = REPO_ROOT / "code" / "ml" / "configs"

ACTIVE_LINEAR_CONFIGS = {
    "esmc": CONFIG_ROOT / "logistic_esmc600m_loogo_final.yaml",
    "esm3_e": CONFIG_ROOT / "structure" / "esm3_structure_conditioned_loogo.yaml",
    "esm3_fl": CONFIG_ROOT / "structure" / "esm3_function_logits_loogo.yaml",
    "esm3_e_fl": CONFIG_ROOT / "structure" / "esm3_e_fl_loogo.yaml",
}

ACTIVE_STRUCTURE_CONFIGS = {
    name: path for name, path in ACTIVE_LINEAR_CONFIGS.items() if name != "esmc"
}

DETERMINISTIC_SELECTION_CONFIGS = {
    "esmc600m": ACTIVE_LINEAR_CONFIGS["esmc"],
    "embedding_knn": CONFIG_ROOT / "knn_esmc600m_loogo.yaml",
    "esm3_e": ACTIVE_LINEAR_CONFIGS["esm3_e"],
    "esm3_fl": ACTIVE_LINEAR_CONFIGS["esm3_fl"],
    "esm3_e_fl": ACTIVE_LINEAR_CONFIGS["esm3_e_fl"],
    "esmc6b": CONFIG_ROOT / "logistic_esmc6b_loogo_final.yaml",
}

PSC_EVALUATION_CONFIGS = (
    ACTIVE_LINEAR_CONFIGS["esmc"],
    CONFIG_ROOT / "logistic_esmc600m_loogo_max.yaml",
    CONFIG_ROOT / "knn_esmc600m_loogo.yaml",
    ACTIVE_LINEAR_CONFIGS["esm3_e"],
    ACTIVE_LINEAR_CONFIGS["esm3_fl"],
    ACTIVE_LINEAR_CONFIGS["esm3_e_fl"],
    CONFIG_ROOT / "logistic_esmc6b_loogo_final.yaml",
)

# Deterministic LOUGO@70 work that is still outstanding, one array task each.
# Kept separate from PSC_EVALUATION_CONFIGS, which is the frozen seven-config
# deterministic set already reported and is asserted to be exactly seven long.
#
# Layer/parameter exploration is deliberately absent. It is dispatched as one
# fixed operating point per task by layer_sweep.py; no development config may
# search transformer depth independently for each node and fold.
PSC_DEVELOPMENT_CONFIGS = (
    CONFIG_ROOT / "svm_esmc600m_loogo.yaml",
    CONFIG_ROOT / "knn_euclidean_esmc600m_loogo.yaml",
)

# Stochastic LOUGO@70 arms. Each is a seed_aggregate whose selection unit is the
# ten-seed mean, so these are dispatched as (config, seed) units rather than as
# whole configs; see run_seeded_baselines.py --shard-index.
PSC_SEEDED_CONFIGS = (
    CONFIG_ROOT / "random_forest_esmc600m_loogo.yaml",
    CONFIG_ROOT / "neural" / "panel" / "mlp_d1_w64_relu_esmc600m_loogo.yaml",
    CONFIG_ROOT / "neural" / "panel" / "mlp_d1_w64_tanh_esmc600m_loogo.yaml",
    CONFIG_ROOT / "neural" / "panel" / "mlp_d1_w256_relu_esmc600m_loogo.yaml",
    CONFIG_ROOT / "neural" / "panel" / "mlp_d1_w256_tanh_esmc600m_loogo.yaml",
    CONFIG_ROOT / "neural" / "panel" / "mlp_d2_w64_relu_esmc600m_loogo.yaml",
    CONFIG_ROOT / "neural" / "panel" / "mlp_d2_w64_tanh_esmc600m_loogo.yaml",
    CONFIG_ROOT / "neural" / "panel" / "mlp_d2_w256_relu_esmc600m_loogo.yaml",
    CONFIG_ROOT / "neural" / "panel" / "mlp_d2_w256_tanh_esmc600m_loogo.yaml",
)

ACTIVE_MLP_CONFIGS = {
    "esmc_mlp": CONFIG_ROOT / "neural" / "esmc600m_mlp_loogo.yaml",
    "esm3_e_mlp": CONFIG_ROOT / "neural" / "esm3_structure_mlp_loogo.yaml",
    "esm3_fl_mlp": CONFIG_ROOT / "neural" / "esm3_function_logits_mlp_loogo.yaml",
    "esm3_e_fl_mlp": CONFIG_ROOT / "neural" / "esm3_e_fl_mlp_loogo.yaml",
}

# (output label, arm A, arm B). Deltas are always A minus B.
ACTIVE_LINEAR_CONTRASTS = (
    ("esm3_fl_minus_e", "esm3_fl", "esm3_e"),
    ("esm3_e_fl_minus_e", "esm3_e_fl", "esm3_e"),
    ("esm3_e_fl_minus_fl", "esm3_e_fl", "esm3_fl"),
    ("esm3_e_minus_esmc", "esm3_e", "esmc"),
    ("esm3_fl_minus_esmc", "esm3_fl", "esmc"),
    ("esm3_e_fl_minus_esmc", "esm3_e_fl", "esmc"),
)


__all__ = [
    "ACTIVE_LINEAR_CONFIGS",
    "ACTIVE_LINEAR_CONTRASTS",
    "ACTIVE_MLP_CONFIGS",
    "ACTIVE_STRUCTURE_CONFIGS",
    "DETERMINISTIC_SELECTION_CONFIGS",
    "PSC_DEVELOPMENT_CONFIGS",
    "PSC_EVALUATION_CONFIGS",
    "PSC_SEEDED_CONFIGS",
]
