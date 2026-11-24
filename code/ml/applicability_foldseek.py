#!/usr/bin/env python3
"""Cache nearest-characterized Foldseek lDDT for manuscript Figure 5B.

conda run -n fz python code/ml/applicability_foldseek.py

Reuse the baseline's characterized matrix and 3Di-only alignment settings.
Deployment queries use the same sequence-validated fold stores, in the same
preference order. Missing structures/alignments are reported, never set to zero.
No labels or prediction scores enter the structural search.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import subprocess
import sys
import tempfile
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "code/structure"))
from audit_folded_structures import audit, write_tsv
from foldseek_similarity import load_qc, resolve_foldseek
from bahd_reference_qc import read_fasta


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--threads", type=int, default=16)
    parser.add_argument("--output", type=Path, default=ROOT / "data/ml/applicability_foldseek.json")
    args = parser.parse_args()
    matrix_path = ROOT / "data/structure/characterized_foldseek.npz"
    settings_path = matrix_path.with_suffix(".json")
    settings = json.loads(settings_path.read_text())
    qc_path = ROOT / settings["qc_manifest"]
    char_rows = load_qc(qc_path)
    app_path = ROOT / "data/ml/applicability_stats.json"
    pid_path = ROOT / "data/ml/applicability_pid.json"
    fasta_path = ROOT / "data/orthology/unchar_BAHD.fa"
    manifest_path = ROOT / "data/structure/fold_manifest.json"
    og_path = ROOT / "data/orthology/BAHDv8_OG.json"
    groups_path = ROOT / "data/ml/results/8fb217da69cb/groups.tsv"
    sources = [matrix_path, settings_path, qc_path, app_path, pid_path,
               fasta_path, manifest_path, og_path, groups_path, Path(__file__)]
    app = json.loads(app_path.read_text())
    pid = json.loads(pid_path.read_text())
    sequences = read_fasta(fasta_path)
    if set(sequences) != set(pid["deploy"]):
        raise ValueError("Deployment FASTA differs from the sequence histogram population")
    ids = list(sequences)
    store_root = ROOT / "data/structure/returned_esmfold2_20260806"
    stores = [store_root / name for name in ("folded_esmfold2", "folded_esmfold2-fast")]
    rows = audit(json.loads(manifest_path.read_text()), sequences.items(), stores,
                 settings["plddt_threshold"])
    audit_path = args.output.with_suffix(".qc.tsv")
    args.output.parent.mkdir(parents=True, exist_ok=True)
    write_tsv(audit_path, rows)
    usable = [row for row in rows if row["usable"]]
    print(f"Validated deployment structures: {len(usable)}/{len(rows)}", flush=True)
    with np.load(matrix_path, allow_pickle=True) as saved:
        char_ids = saved["enzyme_ids"].astype(str).tolist()
        similarity = saved["lddt"].copy()
    if char_ids != [row["enzyme_id"] for row in char_rows]:
        raise ValueError("Structure QC and matrix ID order differ")
    groups = pd.read_csv(groups_path, sep="\t").set_index("enzyme_id")["group"]
    union = groups.loc[char_ids].to_numpy()
    values = {}
    for condition, excluded in (("random", np.eye(len(char_ids), dtype=bool)),
                                ("lougo", union[:, None] == union[None, :])):
        nearest = np.where(excluded, -1, similarity).max(axis=1)
        if np.any((nearest < 0) | (nearest > 1)):
            raise ValueError(f"Missing/invalid characterized lDDT in {condition}")
        values[condition] = nearest.tolist()
    if len(char_ids) != app["cosine_info"]["n_char"]:
        raise ValueError("Characterized histogram population differs")
    binary = resolve_foldseek()
    version = subprocess.check_output([str(binary), "version"], text=True).strip()
    if version != settings["foldseek_version"]:
        raise ValueError("Foldseek version differs from the structural baseline")
    raw_path = args.output.with_suffix(".tsv")
    with tempfile.TemporaryDirectory(prefix="figure5-foldseek-") as tmp:
        tmp = Path(tmp)
        for name, population in (("query", usable), ("target", char_rows)):
            directory = tmp / name
            directory.mkdir()
            for i, row in enumerate(population):
                (directory / f"s{i}.pdb").symlink_to(Path(row["structure_path"]).resolve())
        command = [str(binary), "easy-search", str(tmp / "query"), str(tmp / "target"),
                   str(raw_path), str(tmp / "work"), "--exhaustive-search", "1",
                   "--alignment-type", str(settings["alignment_type"]),
                   "--mask-bfactor-threshold", str(settings["plddt_threshold"]),
                   "-e", str(settings["evalue_ceiling"]), "--max-seqs", str(len(char_ids) + 1),
                   "--threads", str(args.threads), "--format-output", "query,target,lddt", "-v", "1"]
        subprocess.run(command, check=True)
    nearest = np.full(len(usable), -1.0)
    seen = set()
    for line in raw_path.read_text().splitlines():
        query, target, score = line.split("\t")
        i, j = int(query.removeprefix("s")), int(target.removeprefix("s"))
        value = float(score)
        if not (0 <= i < len(usable) and 0 <= j < len(char_ids) and 0 <= value <= 1):
            raise ValueError(f"Invalid Foldseek result: {line}")
        seen.add((i, j))
        nearest[i] = max(nearest[i], value)
    best = {row["enzyme_id"]: float(score) for row, score in zip(usable, nearest) if score >= 0}
    aligned_ids = [name for name in ids if name in best]
    values["deploy"] = [best[name] for name in aligned_ids]
    og = json.loads(og_path.read_text())
    with_char = {name for name, entry in og["orthogroups"].items() if entry["char_enz"]}
    regimes = ["shares_og" if og["og_map"].get(name, {}).get("OG") in with_char
               else "no_char_og" for name in aligned_ids]
    sources += [audit_path, raw_path]
    output = {
        "metric": "Foldseek lDDT similarity (3Di-only); larger is more similar",
        "foldseek_version": version, "alignment_settings": settings,
        "n_characterized": len(char_ids), "n_deployment": len(ids),
        "n_usable_structures": len(usable), "n_aligned_deployment": len(best),
        "n_missing_structures": len(ids) - len(usable),
        "n_no_alignment": len(usable) - len(best),
        "n_ordered_pairs": len(seen), "n_possible_pairs": len(usable) * len(char_ids),
        "deployment_ids": aligned_ids,
        "missing_deployment_ids": [name for name in ids if name not in best],
        "lddt": values, "deployment_regime": {"lddt": regimes},
        "sources_sha256": {str(p.relative_to(ROOT)): hashlib.sha256(p.read_bytes()).hexdigest()
                           for p in sources},
    }
    args.output.write_text(json.dumps(output, indent=2) + "\n")
    print(f"Wrote {args.output}; aligned deployment queries: {len(best)}/{len(ids)}")


if __name__ == "__main__":
    main()
