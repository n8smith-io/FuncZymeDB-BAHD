#!/usr/bin/env python3
"""Render manuscript Figure 1: curated database coverage.

Delegate database counts and page composition to manuscript_database.py.
Requires the annotated database and reference taxonomic inputs.
"""
from manuscript_database import main

if __name__ == "__main__":
    main(1)
