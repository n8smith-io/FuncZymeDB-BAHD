#!/usr/bin/env python3
"""Cache ESM3 function-logit features (ESM3:FL) for the characterized set.

The function head is a channel distinct from the residue embedding: ESM3 returns
``(residues, 8, 260)`` function logits alongside the ``(residues, 1536)``
last-hidden-layer embedding that :mod:`cache_esm3_structure_features` already
caches. Mean-pooling the residue axis and flattening the eight function tracks
gives a 2080-dimensional per-enzyme vector.

Both inputs are cached in one pass so the FL arms are matched to the existing
embedding arms enzyme-for-enzyme:

* ``sequence`` -- sequence only, the control for the ESM3 backbone.
* ``structure`` -- sequence plus ESMFold2 coordinates, with residues below the
  QC manifest's frozen pLDDT threshold replaced by NaN. Identical construction
  to the structure-conditioned embedding cache.

ESM3:FL-SE needs no cache of its own: it is the FL and SE caches concatenated,
which ``features.components`` already does, with the layer declared per
component.

This is a resumable, potentially long CPU/GPU job. A partial checkpoint is
rewritten after every ``--checkpoint-every`` successful enzymes.

Example:
code/utils/run_detached.sh esm3_function_cache \
python code/ml/cache_esm3_function_logits.py \
--qc data/structure/characterized_structure_qc.tsv \
--sequence-output data/ml/embeddings/esm3_function_logits_sequence.npz \
--structure-output data/ml/embeddings/esm3_function_logits_structure.npz
"""

from __future__ import annotations

import argparse
import csv
import hashlib
import importlib.metadata
import json
import os
from pathlib import Path
from typing import Dict, List, Tuple

import numpy as np
import torch
from esm.models.esm3 import ESM3
from esm.sdk.api import ESMProtein, LogitsConfig
from esm.utils.structure.protein_chain import ProteinChain


MODEL_NAME = "esm3-open"
MODEL_REPO = "EvolutionaryScale/esm3-sm-open-v1"
# `function=True` is what distinguishes this cache from the embedding cache.
# `return_embeddings` stays off: the embeddings are already cached, and asking
# for them again here would invite two copies that could silently diverge.
LOGITS_CONFIG = LogitsConfig(sequence=True, function=True)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--qc", required=True)
    parser.add_argument("--sequence-output", required=True)
    parser.add_argument("--structure-output", required=True)
    parser.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    parser.add_argument("--threads", type=int, default=min(40, os.cpu_count() or 1))
    parser.add_argument("--checkpoint-every", type=int, default=10)
    parser.add_argument("--max-proteins", type=int, default=None,
                        help="Diagnostic prefix limit; omit for production caches.")
    return parser.parse_args()


def load_qc(path: Path) -> List[Dict[str, str]]:
    with path.open(newline="") as handle:
        rows = list(csv.DictReader(handle, delimiter="\t"))
    if not rows or any(row.get("usable") != "True" for row in rows):
        raise ValueError("QC manifest must contain a non-empty, fully usable population.")
    thresholds = {float(row["plddt_threshold"]) for row in rows}
    if len(thresholds) != 1:
        raise ValueError(f"Inconsistent QC pLDDT thresholds: {thresholds}")
    return rows


def mean_pool_function_logits(logits: torch.Tensor, sequence_length: int) -> np.ndarray:
    """Mean-pool residues and flatten the function tracks, excluding BOS/EOS.

    ESM3 returns ``(batch, residues, tracks, vocab)``. Pooling before flattening
    is equivalent to flattening first and costs less; the track axis is kept
    distinct in the feature order so a track is contiguous in the vector.
    """
    value = logits.detach().cpu().float()
    if value.ndim == 4:
        if value.shape[0] != 1:
            raise ValueError(f"Expected batch size 1, got {tuple(value.shape)}")
        value = value[0]
    if value.ndim != 3:
        raise ValueError(
            f"Expected a residue-by-track-by-vocab tensor, got {tuple(value.shape)}"
        )
    if value.shape[0] == sequence_length + 2:
        value = value[1:-1]
    elif value.shape[0] != sequence_length:
        raise ValueError(
            f"Function logits have {value.shape[0]} positions "
            f"for a {sequence_length}-residue protein."
        )
    pooled = value.mean(dim=0)  # (tracks, vocab)
    return pooled.reshape(-1).numpy().astype(np.float32, copy=False)


def embed(model: ESM3, protein: ESMProtein) -> np.ndarray:
    with torch.no_grad():
        tensor = model.encode(protein)
        output = model.logits(tensor, LOGITS_CONFIG)
    logits = getattr(output.logits, "function", None)
    if logits is None:
        raise RuntimeError("ESM3 returned no function logits.")
    return mean_pool_function_logits(logits, len(protein.sequence))


def save_cache(
    path: Path,
    ids: List[str],
    values: List[np.ndarray],
    plm: str,
    metadata: Dict[str, object],
) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_name(path.name + ".tmp.npz")
    np.savez_compressed(
        temporary,
        array=np.stack(values),
        ids=np.asarray(ids, dtype=object),
        plm=plm,
        metadata=json.dumps(metadata, sort_keys=True),
    )
    temporary.replace(path)


def load_partial(path: Path) -> Tuple[List[str], List[np.ndarray]]:
    if not path.is_file():
        return [], []
    with np.load(path, allow_pickle=True) as payload:
        return (
            [str(value) for value in payload["ids"]],
            [row.copy() for row in np.asarray(payload["array"], dtype=np.float32)],
        )


def cached_model_revision() -> str | None:
    hub = Path(os.environ.get("HF_HOME", Path.home() / ".cache/huggingface")) / "hub"
    ref = hub / "models--EvolutionaryScale--esm3-sm-open-v1/refs/main"
    return ref.read_text().strip() if ref.is_file() else None


def main() -> int:
    args = parse_args()
    if args.device == "cuda" and not torch.cuda.is_available():
        raise SystemExit("CUDA requested but unavailable; pass --device cpu explicitly.")
    torch.set_num_threads(args.threads)
    qc_path = Path(args.qc)
    rows = load_qc(qc_path)
    if args.max_proteins is not None:
        if args.max_proteins < 1:
            raise SystemExit("--max-proteins must be positive.")
        rows = rows[:args.max_proteins]
    threshold = float(rows[0]["plddt_threshold"])
    sequence_output = Path(args.sequence_output)
    structure_output = Path(args.structure_output)
    sequence_partial = sequence_output.with_name(sequence_output.stem + ".partial.npz")
    structure_partial = structure_output.with_name(structure_output.stem + ".partial.npz")

    seq_ids, seq_values = load_partial(sequence_partial)
    struct_ids, struct_values = load_partial(structure_partial)
    if seq_ids != struct_ids:
        raise SystemExit("Sequence and structure partial checkpoints contain different IDs.")
    expected_prefix = [row["enzyme_id"] for row in rows[:len(seq_ids)]]
    if seq_ids != expected_prefix:
        raise SystemExit("Partial checkpoint is not a prefix of the current QC manifest.")

    print(f"loading {MODEL_NAME} on {args.device}; resuming at {len(seq_ids)}/{len(rows)}")
    model = ESM3.from_pretrained(MODEL_NAME).to(args.device)
    model.eval()
    metadata = {
        "model": MODEL_NAME,
        "model_repo": MODEL_REPO,
        "model_revision": cached_model_revision(),
        "esm_version": importlib.metadata.version("esm"),
        "torch_version": torch.__version__,
        "device": args.device,
        "threads": args.threads,
        "channel": "function_logits",
        "pooling": "mean over residues, tracks flattened; BOS/EOS excluded",
        "qc_manifest": str(qc_path),
        "qc_manifest_sha256": hashlib.sha256(qc_path.read_bytes()).hexdigest(),
        "plddt_threshold": threshold,
        "script_sha256": hashlib.sha256(Path(__file__).read_bytes()).hexdigest(),
    }

    for index, row in enumerate(rows[len(seq_ids):], start=len(seq_ids)):
        chain = ProteinChain.from_pdb(row["structure_path"])
        structure_protein = ESMProtein.from_protein_chain(chain)
        # The function track is what is being measured, so it must not also be
        # supplied as input; an annotated protein would leak the answer.
        structure_protein.function_annotations = None
        confidence = json.loads(Path(row["confidence_path"]).read_text())
        per_residue = torch.as_tensor(confidence["plddt_per_residue"], dtype=torch.float32)
        if per_residue.numel() != len(structure_protein.sequence):
            raise RuntimeError(f"Confidence length drift for {row['enzyme_id']}.")
        low_confidence = per_residue < threshold
        coordinates = structure_protein.coordinates.clone()
        coordinates[low_confidence] = torch.nan
        structure_protein.coordinates = coordinates

        sequence_protein = ESMProtein(sequence=structure_protein.sequence)
        sequence_protein.function_annotations = None
        seq_values.append(embed(model, sequence_protein))
        struct_values.append(embed(model, structure_protein))
        seq_ids.append(row["enzyme_id"])
        struct_ids.append(row["enzyme_id"])
        print(
            f"[{index + 1}/{len(rows)}] {row['enzyme_id']} "
            f"masked={int(low_confidence.sum())}/{len(low_confidence)}",
            flush=True,
        )
        if (index + 1) % args.checkpoint_every == 0:
            save_cache(
                sequence_partial, seq_ids, seq_values, "esm3-function-logits-sequence", metadata
            )
            save_cache(
                structure_partial,
                struct_ids,
                struct_values,
                "esm3-function-logits-structure",
                {**metadata, "coordinate_mask": "NaN where residue pLDDT < threshold"},
            )

    save_cache(sequence_output, seq_ids, seq_values, "esm3-function-logits-sequence", metadata)
    save_cache(
        structure_output,
        struct_ids,
        struct_values,
        "esm3-function-logits-structure",
        {**metadata, "coordinate_mask": "NaN where residue pLDDT < threshold"},
    )
    print(f"wrote {sequence_output}")
    print(f"wrote {structure_output}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
