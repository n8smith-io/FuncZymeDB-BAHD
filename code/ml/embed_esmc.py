#!/usr/bin/env python3
"""
embed_esmc.py

Generate the all-layer, mean-pooled ESMC embedding cache the layer sweep needs.

Writes an `features.EmbeddingCache` npz of shape (n_sequences, n_layers, d).
Mean pooling happens **here**, not in the model call: the local OSS
`LogitsConfig` has no `return_mean_hidden_states` -- that option exists only in
the Forge SDK used by the reference notebook. Locally the model returns
per-residue hidden states for every layer, so this script pools them, excluding
BOS, EOS and padding positions.

Two backends, selected by model name:

- `esmc_300m`, `esmc_600m` -- the `esm` package's native loader. Weights come
  from HuggingFace on first use and are cached under HF_HOME.
- `esmc_6b` -- HuggingFace `transformers` (the 6B weights ship in transformers
  format, not the esm-native .pth). Requires transformers >= 4.57, which is what
  wrote the published config; the pinned 4.48 does not know `model_type: esmc`.

Timings are reported per sequence and written into the cache metadata. They feed
the serving-latency argument directly (plan 6.5/6.6): the reviewers' ~3.8 s
ESMFold figure is a GPU number, and the response letter rests on measured CPU
numbers from the production host.

Usage examples:

1) Characterized set, all layers, ESMC-600M (the layer sweep input):
python code/ml/embed_esmc.py \
--fasta data/database/BAHDv8.pfam.fa \
--model esmc_600m \
--out data/ml/embeddings/esmc_600m_all_layers.npz

2) Proteome-wide pass at one selected layer, after the sweep resolves:
python code/ml/embed_esmc.py \
--fasta data/orthology/unchar_BAHD.fa \
--model esmc_600m \
--layer 24 \
--out data/ml/embeddings/esmc_600m_layer24_unchar.npz

3) Resume an interrupted run (existing ids are skipped):
python code/ml/embed_esmc.py \
--fasta data/database/BAHDv8.pfam.fa \
--model esmc_600m \
--out data/ml/embeddings/esmc_600m_all_layers.npz \
--resume
"""

from __future__ import annotations

import argparse
import os
import sys
import time
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence, Tuple

import numpy as np

REPO_ROOT = Path(__file__).resolve().parents[2]
UTILS_DIR = REPO_ROOT / "code" / "utils"
if str(UTILS_DIR) not in sys.path:
    sys.path.insert(0, str(UTILS_DIR))

from data import load_fasta, sha256_file  # noqa: E402
from env import load_project_env  # noqa: E402
from features import EmbeddingCache  # noqa: E402

NATIVE_MODELS = {"esmc_300m", "esmc_600m"}
MODEL_REPOS = {
    "esmc_600m": "EvolutionaryScale/esmc-600m-2024-12",
    "esmc_6b": "EvolutionaryScale/esmc-6b-2024-12",
}
# Architecture parameters from the published config.json; the 6B is not in the
# esm package's local model registry, so it is constructed explicitly.
HF_MODELS = {
    "esmc_6b": {
        "repo": "EvolutionaryScale/esmc-6b-2024-12",
        "d_model": 2560,
        "n_heads": 40,
        "n_layers": 80,
    }
}


# -- backends ------------------------------------------------------------


class NativeESMC:
    """ESMC via the `esm` package (300M / 600M)."""

    def __init__(self, name: str, device: str = "cpu"):
        from esm.models.esmc import ESMC

        self.name = name
        self.device = device
        self.model = ESMC.from_pretrained(name).to(device).eval()
        self.model_repo = MODEL_REPOS.get(name, name)
        try:
            from huggingface_hub import snapshot_download

            snapshot = snapshot_download(
                repo_id=self.model_repo, local_files_only=True
            )
            self.model_revision = Path(snapshot).name
        except Exception:
            self.model_revision = "unresolved"

    def encode(self, sequence: str):
        from esm.sdk.api import ESMProtein

        # encode() returns an ESMProteinTensor; the token ids live on .sequence
        return self.model.encode(ESMProtein(sequence=sequence)).sequence

    def hidden_states(self, token_batch, attention_mask=None) -> np.ndarray:
        """Return (n_layers, batch, seq_len, d) hidden states.

        Note the local API quirk: ``ith_hidden_layer=-1`` means *all* layers, not
        the last one. Slicing a single layer is done by passing its index.
        """
        import torch
        from esm.sdk.api import LogitsConfig

        with torch.no_grad():
            output = self.model.forward(sequence_tokens=token_batch)
        return output.hidden_states.float().cpu().numpy()

    @property
    def pad_id(self) -> int:
        return int(getattr(self.model.tokenizer, "pad_token_id", 1))


class SafetensorsESMC(NativeESMC):
    """ESMC-6B from the published safetensors shards.

    The 6B is absent from the `esm` package's local model registry and its
    weights ship in HuggingFace layout rather than the esm-native .pth the 600M
    uses. It does **not** need `transformers`: the published tensor names are the
    esm package's own ESMC architecture names under an `esmc.` prefix, so the
    architecture is constructed directly and the shards are loaded into it.

    (Stock transformers cannot read these weights anyway -- `model_type: esmc` is
    unregistered even in 4.57, and upgrading past 4.48.2 violates esm 3.2.0's own
    pin. Going through esm keeps the single `fz` environment intact.)
    """

    @staticmethod
    def _rename(key: str) -> str:
        """Map published checkpoint names onto the esm ESMC architecture.

        Two differences, both cosmetic: the trunk carries an `esmc.` prefix the
        architecture does not, and the masked-LM head ships as `lm_head.*` where
        the architecture calls it `sequence_head.*` (same six tensors).
        """
        if key.startswith("esmc."):
            return key[len("esmc.") :]
        if key.startswith("lm_head."):
            return "sequence_head." + key[len("lm_head.") :]
        return key

    def __init__(self, name: str, device: str = "cpu", dtype: str = "float32"):
        import torch
        from esm.models.esmc import ESMC
        from esm.tokenization import get_esmc_model_tokenizers
        from huggingface_hub import snapshot_download
        from safetensors.torch import load_file

        spec = HF_MODELS[name]
        self.name = name
        self.device = device

        local_dir = snapshot_download(
            repo_id=spec["repo"], allow_patterns=["*.safetensors", "*.json"]
        )
        self.model_repo = spec["repo"]
        self.model_revision = Path(local_dir).name
        model = ESMC(
            d_model=spec["d_model"],
            n_heads=spec["n_heads"],
            n_layers=spec["n_layers"],
            tokenizer=get_esmc_model_tokenizers(),
            # Flash attention is CUDA-only; this host is CPU.
            use_flash_attn=(device != "cpu"),
        )

        state: Dict[str, Any] = {}
        for shard in sorted(Path(local_dir).glob("*.safetensors")):
            for key, tensor in load_file(str(shard)).items():
                state[self._rename(key)] = tensor

        missing, unexpected = model.load_state_dict(state, strict=False)
        if missing:
            raise SystemExit(
                f"6B checkpoint is missing {len(missing)} tensor(s) the architecture "
                f"expects, e.g. {list(missing)[:5]}. Refusing to run a partly "
                "initialised model."
            )
        if unexpected:
            print(
                f"note: {len(unexpected)} unused tensor(s) in the checkpoint "
                f"(e.g. {list(unexpected)[:3]}) -- expected for the LM head.",
                file=sys.stderr,
            )

        if dtype == "bfloat16":
            model = model.to(torch.bfloat16)
        self.model = model.to(device).eval()


def build_backend(model: str, device: str, dtype: str):
    if model in NATIVE_MODELS:
        return NativeESMC(model, device=device)
    if model in HF_MODELS:
        return SafetensorsESMC(model, device=device, dtype=dtype)
    raise SystemExit(
        f"Unknown model {model!r}. Available: {sorted(NATIVE_MODELS | set(HF_MODELS))}"
    )


# -- pooling -------------------------------------------------------------


def mean_pool(
    hidden: np.ndarray, lengths: Sequence[int]
) -> np.ndarray:
    """Mean-pool (n_layers, batch, seq, d) over real residues -> (batch, n_layers, d).

    BOS and EOS are excluded along with padding. Including them would mix two
    special-token vectors into every protein's representation, and their weight
    grows as sequences get shorter -- a length-correlated artefact in a family
    where length varies.
    """
    n_layers, batch, seq_len, d = hidden.shape
    out = np.zeros((batch, n_layers, d), dtype=np.float32)
    for b, length in enumerate(lengths):
        # token layout is [BOS] residues [EOS]; keep residues only
        start, stop = 1, 1 + int(length)
        if stop <= start or stop > seq_len:
            raise ValueError(
                f"Sequence {b}: cannot pool residues [{start}:{stop}] out of {seq_len} tokens."
            )
        out[b] = hidden[:, b, start:stop, :].mean(axis=1)
    return out


def embed_sequences(
    backend,
    sequences: Dict[str, str],
    *,
    layer: Optional[int] = None,
    report_every: int = 25,
) -> Tuple[List[str], np.ndarray, List[float]]:
    """Embed one sequence at a time, mean-pooling every layer.

    One at a time is deliberate: padding a batch of unequal lengths wastes the
    compute that dominates on CPU, and single-sequence forwards still saturate
    the cores through BLAS. It also makes per-sequence timings meaningful, which
    is what the serving-latency argument needs.
    """
    import torch

    ids = list(sequences)
    vectors: List[np.ndarray] = []
    timings: List[float] = []
    total = len(ids)

    for i, seq_id in enumerate(ids, start=1):
        sequence = sequences[seq_id]
        start = time.perf_counter()
        tokens = backend.encode(sequence)
        if tokens.ndim == 1:
            tokens = tokens.unsqueeze(0)
        hidden = backend.hidden_states(tokens)
        pooled = mean_pool(hidden, [len(sequence)])[0]
        if layer is not None:
            pooled = pooled[layer : layer + 1]
        vectors.append(pooled.astype(np.float32))
        timings.append(time.perf_counter() - start)

        if i % report_every == 0 or i == total:
            median = float(np.median(timings))
            eta = median * (total - i) / 60.0
            print(
                f"  [{i}/{total}] median {median:.2f} s/seq  eta {eta:.1f} min",
                flush=True,
            )

    return ids, np.stack(vectors), timings


def select_shard(
    sequences: Dict[str, str], shard_index: int, num_shards: int
) -> Dict[str, str]:
    """Deterministically select one interleaved shard in FASTA order.

    Interleaving, rather than contiguous slicing, spreads taxonomic blocks and
    usually spreads sequence lengths without changing the source FASTA. Shard
    outputs are reordered to exact FASTA order by merge_embedding_shards.py.
    """
    if num_shards < 1:
        raise ValueError("num_shards must be at least 1")
    if not 0 <= shard_index < num_shards:
        raise ValueError(
            f"shard_index={shard_index} must be in [0, {num_shards})"
        )
    return dict(list(sequences.items())[shard_index::num_shards])


# -- main ----------------------------------------------------------------


def main(argv: Optional[List[str]] = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__.split("\n")[3])
    parser.add_argument("--fasta", required=True)
    parser.add_argument("--out", required=True)
    parser.add_argument(
        "--model", default="esmc_600m",
        choices=sorted(NATIVE_MODELS | set(HF_MODELS)),
    )
    parser.add_argument(
        "--layer", type=int, default=None,
        help="Keep only this layer index. Omit to cache all layers (the sweep input).",
    )
    parser.add_argument("--device", default="cpu")
    parser.add_argument("--dtype", default="float32", choices=["float32", "bfloat16"])
    parser.add_argument(
        "--threads", type=int, default=None,
        help="torch intra-op threads. Defaults to all cores.",
    )
    parser.add_argument("--limit", type=int, default=None, help="Embed only the first N (smoke test).")
    parser.add_argument(
        "--num-shards", type=int, default=1,
        help="Split the FASTA deterministically across this many independent jobs.",
    )
    parser.add_argument(
        "--shard-index", type=int, default=0,
        help="Zero-based shard to run; must be smaller than --num-shards.",
    )
    parser.add_argument(
        "--resume", action="store_true",
        help="Skip ids already present in --out and merge.",
    )
    args = parser.parse_args(argv)

    import torch

    load_project_env()  # optional host overrides: HF_HOME, TORCH_HOME, tool paths
    threads = args.threads or os.cpu_count() or 1
    torch.set_num_threads(threads)

    all_sequences = load_fasta(args.fasta)
    try:
        sequences = select_shard(all_sequences, args.shard_index, args.num_shards)
    except ValueError as exc:
        parser.error(str(exc))
    if args.limit:
        sequences = dict(list(sequences.items())[: args.limit])

    existing: Optional[EmbeddingCache] = None
    out_path = Path(args.out)
    if args.resume and out_path.exists():
        existing = EmbeddingCache.load(out_path)
        before = len(sequences)
        sequences = {k: v for k, v in sequences.items() if k not in set(existing.ids)}
        print(f"resume: {before - len(sequences)} already cached, {len(sequences)} to go")

    if not sequences:
        print("nothing to embed")
        return 0

    print(
        f"model={args.model} device={args.device} threads={threads} "
        f"shard={args.shard_index}/{args.num_shards} sequences={len(sequences)}",
        flush=True,
    )
    load_start = time.perf_counter()
    backend = build_backend(args.model, args.device, args.dtype)
    load_seconds = time.perf_counter() - load_start
    print(f"model loaded in {load_seconds:.1f} s", flush=True)

    ids, array, timings = embed_sequences(backend, sequences, layer=args.layer)

    if existing is not None:
        ids = list(existing.ids) + ids
        array = np.concatenate([existing.array, array], axis=0)

    metadata = {
        "model": args.model,
        "model_repo": getattr(backend, "model_repo", "unresolved"),
        "model_revision": getattr(backend, "model_revision", "unresolved"),
        "device": args.device,
        "dtype": args.dtype,
        "threads": threads,
        "pooling": "mean over residues, BOS/EOS and padding excluded",
        "layer": args.layer,
        "source_fasta": str(args.fasta),
        "source_fasta_sha256": sha256_file(args.fasta),
        "embedding_script_sha256": sha256_file(Path(__file__)),
        "source_sequence_count": len(all_sequences),
        "shard_index": args.shard_index,
        "num_shards": args.num_shards,
        "model_load_seconds": round(load_seconds, 2),
        "seconds_per_sequence_median": round(float(np.median(timings)), 3),
        "seconds_per_sequence_mean": round(float(np.mean(timings)), 3),
        "seconds_per_sequence_max": round(float(np.max(timings)), 3),
        "host_cpu_count": os.cpu_count(),
    }
    cache = EmbeddingCache(
        plm=args.model, ids=ids, array=array, metadata=metadata
    )
    cache.save(out_path)

    print(
        f"\nwrote {out_path}\n"
        f"  shape {array.shape}  ({array.nbytes / 1e6:.1f} MB)\n"
        f"  median {metadata['seconds_per_sequence_median']} s/sequence on "
        f"{threads} {args.device} threads"
    )
    return 0


if __name__ == "__main__":
    sys.exit(main())
