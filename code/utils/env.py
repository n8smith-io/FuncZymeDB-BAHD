#!/usr/bin/env python3
"""
env.py

One way to load the project's `.env`, for every script that needs it.

Scripts previously each did their own thing -- some called `load_dotenv()` with
no path (which resolves against the *current working directory*, so it silently
found nothing when a script was run from elsewhere), some hand-parsed the file.
This module is the single mechanism: it always resolves `.env` from the repo
root, so it behaves the same regardless of where the process was started.

`.env` is optional. Nothing in the repo requires a secret to run: the ESMC and
ESM3 weights are public on HuggingFace and download without a token. `.env`
carries local overrides -- tool paths and cache locations that differ between
hosts -- and is git-ignored, so host-specific settings never end up in a commit.

Usage:

    from env import load_project_env  # after inserting code/utils on sys.path
    load_project_env()

See `.env.example` for the recognised variables.
"""

from __future__ import annotations

import os
from pathlib import Path
from typing import Dict, Optional

REPO_ROOT = Path(__file__).resolve().parents[2]
ENV_PATH = REPO_ROOT / ".env"

_loaded = False


def load_project_env(
    path: Optional[Path | str] = None, *, override: bool = False
) -> Optional[Path]:
    """Load the repo-root `.env` into `os.environ`. Idempotent.

    Returns the path loaded, or None when no `.env` exists -- which is not an
    error. Existing environment variables win unless ``override`` is set, so an
    explicit `FZ_MMSEQS_BIN=... python ...` beats the file.
    """
    global _loaded
    target = Path(path) if path else ENV_PATH
    if _loaded and path is None:
        return target if target.exists() else None
    if not target.exists():
        _loaded = True
        return None

    try:
        from dotenv import load_dotenv

        load_dotenv(target, override=override)
    except ImportError:
        # python-dotenv is in fz.yaml, but a bare parse keeps this usable in a
        # minimal interpreter rather than failing at import time.
        for line in target.read_text(encoding="utf-8").splitlines():
            line = line.strip()
            if not line or line.startswith("#") or "=" not in line:
                continue
            key, _, value = line.partition("=")
            key, value = key.strip(), value.strip().strip("'\"")
            if value and (override or key not in os.environ):
                os.environ[key] = value

    _loaded = True
    return target


def get(name: str, default: Optional[str] = None) -> Optional[str]:
    """Read a project variable, loading `.env` first if it has not been read."""
    load_project_env()
    return os.environ.get(name, default)


def describe() -> Dict[str, Optional[str]]:
    """Recognised variables and their current values, for run manifests."""
    load_project_env()
    return {
        name: os.environ.get(name)
        for name in ("FZ_MMSEQS_BIN", "FZ_FOLDSEEK_BIN", "HF_HOME", "TORCH_HOME")
    }


__all__ = ["ENV_PATH", "REPO_ROOT", "describe", "get", "load_project_env"]
