#!/usr/bin/env python3
"""
provenance.py

Run manifests and config hashing.

Every reported number must be reproducible from a recorded config: reviewers may
ask which code produced which figure, and the honest answer has to be a path.
Results are keyed by config hash so a figure traces to exactly one run.

The version capture is not boilerplate. ESM models are moving fast and
everything in the submitted manuscript was benchmarked on ESMC-600M, so model
versions and weight hashes are pinned and recorded (plan 4.0). MMseqs2
parameters are recorded because percent identity is load-bearing in five places
and only comparable if computed identically.
"""

from __future__ import annotations

import hashlib
import json
import platform
import subprocess
from dataclasses import dataclass, field
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Dict, Optional

REPO_ROOT = Path(__file__).resolve().parents[2]
DEFAULT_RESULTS_DIR = REPO_ROOT / "data" / "ml" / "results"


def canonical_json(payload: Any) -> str:
    return json.dumps(payload, sort_keys=True, separators=(",", ":"), default=str)


#: Config keys that schedule the work without changing its result, as
#: ``(section, key)``. They are recorded in the manifest but excluded from the
#: hash: ``n_jobs`` is a core count, so leaving it in the identity means the
#: same science lands in a different results directory whenever the machine's
#: load changes, and two runs that should be one cannot be compared or resumed
#: by hash. Determinism is unaffected -- parallelism here is across label nodes,
#: which are independent (spec H1).
#:
#: Legacy note: result directories written before 2026-08-04 by a config that
#: set ``n_jobs`` carry a hash that included it, so recomputing their hash from
#: their own manifest now gives a different value. The headline LOOGO run
#: (``580e73c8dd95``) is unaffected -- its config never set the key.
NON_SCIENTIFIC_KEYS = (("model", "n_jobs"),)


def scientific_config(config: Dict[str, Any]) -> Dict[str, Any]:
    """``config`` with the scheduling knobs removed, for hashing."""
    stripped = {
        key: dict(value) if isinstance(value, dict) else value
        for key, value in config.items()
    }
    for section, key in NON_SCIENTIFIC_KEYS:
        if isinstance(stripped.get(section), dict):
            stripped[section].pop(key, None)
    return stripped


def config_hash(config: Dict[str, Any], length: int = 12) -> str:
    payload = canonical_json(scientific_config(config))
    digest = hashlib.sha256(payload.encode("utf-8")).hexdigest()
    return digest[:length]


def git_sha(repo_root: Path = REPO_ROOT) -> str:
    try:
        out = subprocess.run(
            ["git", "-C", str(repo_root), "rev-parse", "HEAD"],
            capture_output=True,
            text=True,
            check=True,
        )
        sha = out.stdout.strip()
    except Exception:
        return "unknown"
    try:
        dirty = subprocess.run(
            ["git", "-C", str(repo_root), "status", "--porcelain"],
            capture_output=True,
            text=True,
            check=True,
        )
        if dirty.stdout.strip():
            sha += "-dirty"
    except Exception:
        pass
    return sha


def library_versions() -> Dict[str, str]:
    versions: Dict[str, str] = {"python": platform.python_version()}
    for name in ("numpy", "sklearn", "scipy", "torch", "pandas"):
        try:
            module = __import__(name)
            versions[name] = getattr(module, "__version__", "unknown")
        except Exception:
            versions[name] = "absent"
    return versions


@dataclass
class Manifest:
    """Everything needed to reproduce one reported result."""

    config: Dict[str, Any]
    extra: Dict[str, Any] = field(default_factory=dict)
    created_utc: str = field(
        default_factory=lambda: datetime.now(timezone.utc).isoformat(timespec="seconds")
    )

    @property
    def hash(self) -> str:
        return config_hash(self.config)

    def to_dict(self) -> Dict[str, Any]:
        return {
            "config_hash": self.hash,
            "created_utc": self.created_utc,
            "git_sha": git_sha(),
            "platform": platform.platform(),
            "libraries": library_versions(),
            "config": self.config,
            **self.extra,
        }

    def results_dir(self, base: Path | str = DEFAULT_RESULTS_DIR) -> Path:
        path = Path(base) / self.hash
        path.mkdir(parents=True, exist_ok=True)
        return path

    def write(self, base: Path | str = DEFAULT_RESULTS_DIR) -> Path:
        directory = self.results_dir(base)
        path = directory / "manifest.json"
        with open(path, "w", encoding="utf-8") as handle:
            json.dump(self.to_dict(), handle, indent=1, default=str)
        return path


def write_json(payload: Any, path: Path | str) -> Path:
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    with open(path, "w", encoding="utf-8") as handle:
        json.dump(payload, handle, indent=1, default=str)
    return path


def write_rows_tsv(rows, path: Path | str) -> Path:
    """Write a list of flat dicts as TSV, union of keys, stable column order."""
    rows = list(rows)
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    if not rows:
        path.write_text("", encoding="utf-8")
        return path
    columns: list = []
    for row in rows:
        for key in row:
            if key not in columns:
                columns.append(key)
    with open(path, "w", encoding="utf-8") as handle:
        handle.write("\t".join(columns) + "\n")
        for row in rows:
            handle.write(
                "\t".join("" if row.get(c) is None else str(row.get(c)) for c in columns)
                + "\n"
            )
    return path


__all__ = [
    "DEFAULT_RESULTS_DIR",
    "Manifest",
    "canonical_json",
    "config_hash",
    "git_sha",
    "library_versions",
    "write_json",
    "write_rows_tsv",
]
