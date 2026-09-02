# Methods — Utilities

Small, general-purpose helpers that are not specific to one analysis area.

- `run_detached.sh` — launches a long-running command in its own session
  (`setsid`) so it survives the shell that started it, logging to `data/logs/`
  and refusing to start a duplicate of a job already running. Required for
  anything over a few minutes; see `code/conventions.md`.
- `fasta_single_line.sh` — rewrites a FASTA so each record's sequence occupies a
  single line, simplifying downstream text processing.

Utilities here are flat and semantically named; they are not a numbered
pipeline.
