#!/usr/bin/env python3
"""Render manuscript Figure 4: orthogroups and experimental evidence.

Delegate group summaries and page composition to manuscript_database.py.
Use the supplied assay artwork as a figure input, not a derived prediction.
"""
from manuscript_database import main

if __name__ == "__main__":
    main(4)
