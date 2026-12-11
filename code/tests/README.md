# Automated tests

Run tests from the repository root using the `fz` environment.

```bash
python -m pytest -q code/tests -m "not study_inputs"
```

This is the checkout-level suite. It covers database parsing and identifiers, reference assignment, model evaluation, metrics, provenance, data alignment, structure-store utilities and manuscript export logic. Synthetic fixtures are used where possible so routine checks do not require a complete set of study artifacts.

Tests marked `study_inputs` use generated databases, frozen candidate workbooks, evaluation outputs and manuscript fonts. A compatibility check for the earlier date-based evaluation also requires its saved partition. To include these tests, prepare the required inputs using the [workflow guides](../README.md) and run:

```bash
python -m pytest -q code/tests
```

The marker distinguishes tests by their input requirements, not by their importance. A passing checkout suite does not establish that all manuscript artifacts have been regenerated and validated.
