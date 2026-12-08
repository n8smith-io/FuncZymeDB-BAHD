#!/usr/bin/env python3
"""Render manuscript Figure 2: the donor–acceptor reaction network.

Delegate counts and layout to manuscript_database.py. The fixed overlap
annotation controls the placement of highlights, not the network weights.
"""
from manuscript_database import main

if __name__ == "__main__":
    main(2)
