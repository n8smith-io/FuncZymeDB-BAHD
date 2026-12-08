# Protein structures and Foldseek comparisons

This optional workflow provides structure inputs for the structural benchmark arms. The sequence-based query interfaces do not depend on a completed structure store.

The structural benchmark uses a manifest linking enzyme identifiers to sequence hashes, a store of folded proteins and a Foldseek similarity matrix. Keep model-specific fold stores separate so that two models can supply structures for the same sequence.

| Stage | Script | Input and output |
| --- | --- | --- |
| Register proteins | `build_fold_manifest.py` | Convert input sequences into the manifest and folding queue. |
| Fold and ingest | `fold_esmfold2.py`, `ingest_folded_structures.py` | Generate structures, then map the sequence-keyed store back to enzyme records. |
| Quality control | `audit_folded_structures.py` | Check requested FASTA coverage, coordinates and sequence consistency before benchmarking. |
| Compare structures | `foldseek_similarity.py` | Run structural comparisons and produce the matrix consumed by the ML transfer baseline. |
| Retrieve existing structures | `build_structure_database.py` | Download available PDB or AlphaFold records and annotate the enzyme database. `place_structures_in_directory.py` also accepts externally predicted AlphaFold outputs. |

ESMFold2 uses a separate environment because its `esm` package and Python version differ from those used for ESMC and ESM3.

```bash
conda env create -f code/structure/esmfold2.yaml
```

The Slurm templates and `make_fold_bundle.sh` support GPU folding on Bridges-2. For an existing folded set, start with the audit and similarity steps. Use `--help` for the manifest, FASTA, store and matrix arguments.
