# Model configurations

Most of these YAML files configure the grouped evaluation harness in [run.py](../run.py). Evaluation files specify the database snapshot, feature representation, grouping rule and estimator. The harness records a configuration hash so that downstream analysis can identify the exact run. Model-selection and comparison-policy files instead describe the rules used by the associated analysis scripts.

- Files named `*_loogo*.yaml` generally use the union-group evaluation (LOUGO@70); the historical filenames retain the original LOOGO terminology.
- `*_loco*.yaml` configure sequence-cluster holdout analyses.
- `*_temporal.yaml` is a template for the temporal holdout, not a directly runnable benchmark configuration.
- [neural/](neural/) and [structure/](structure/) organize the neural architecture and structure-representation comparisons.
- `global_configuration_lr_loogo.yaml` is read by `global_configuration_lr.py` for complete-configuration logistic model selection; `method_acceptance_gate.yaml` describes the comparison criteria.

The [model guide](../README.md) identifies the principal benchmark and the selected deployment record. Not every configuration is a primary result: some are retained for sensitivity or secondary analyses. Check data paths and expected hashes against the corresponding generated inputs before running a configuration.

The `evaluation.role` and `evaluation.selection_eligible` fields distinguish model candidates, baselines and descriptive sensitivity runs. The pinned method acceptance record is an input to model selection; do not edit it as ordinary explanatory documentation.
