# Code Conventions

- Keep docstring shell examples flush-left for copy/paste.
- Use a single trailing `\` for shell line continuation.
- Do not indent continuation lines in command examples.
- Do not encode workflow order in filenames with `00_`, `01_`, etc.; use
  semantic script names unless a directory is explicitly a numbered pipeline.
- Numbered pipeline directories (currently `code/ml/prediction/`) use `00_`,
  `01_`, ... prefixes on script filenames to encode workflow order. Flat utility
  directories do not.
- Do not encode version numbers in filenames (`utils_v12.py`). Git already
  tracks version history; use semantic names and let commits carry the version.
- Use `.msa.fa` for multiple-sequence alignment FASTA outputs.
- All generated figures should include an editable `.svg` output wherever the
  tool supports it. Use `.pdf` as an additional print copy for multi-page or
  complex layouts. Never output `.png` as the primary publication artifact;
  PNGs are previews only.
- Manuscript supplementary figures use portrait US Letter pages (8.5 × 11
  inches). Put panel titles and explanatory/statistical annotations in the
  caption; retain panel letters, axis labels, and legends needed to read plots.

## Plotting data and calculations

- **Never hardcode scientific measurements, statistics, or plotted data in
  plotting code.** Calculate them from the underlying scientific inputs using
  reproducible analysis code. Constants specifying methods (such as a declared
  layer or support threshold), labels, colors, and layout are permitted.
- **Never retrieve data from an existing figure.** Do not digitize raster
  images, recover marker/bar coordinates from PDF or SVG paths, or use drawing
  geometry, screenshots, or figure-derived tables as numerical inputs. A
  previous figure can guide styling, never supply measurements.
- Plot-generation scripts must calculate the displayed statistics from the
  source data, or invoke the documented analysis that calculates them. Cached
  scientific inputs such as sequence embeddings are valid inputs; a table
  recovered from a figure is not. Record source paths, content hashes,
  preprocessing, population, and calculation parameters in provenance outputs.
- If a required scientific input is missing, report the missing input and
  obtain or regenerate it. Do not substitute values recovered from a figure.

## Paths

- Scripts run from the project root. Command examples use root-relative paths
  (`python code/ml/train_function_classifier.py --fasta_file data/database/...`).
- A script that needs an absolute anchor defines
  `REPO_ROOT = Path(__file__).resolve().parents[N]` where `N` is its depth below
  the root — `2` for `code/<area>/`, `3` for `code/<area>/<subarea>/`. Verify
  this after moving a file; the depth is easy to get silently wrong.
- Code reads from and writes to `data/`, `results/`, and `scratch/`. Never write
  generated artifacts back into `code/`.

## Imports

- There is no `code/__init__.py`, and `code/` is deliberately not a package —
  `code` is a Python standard-library module name, and shadowing it breaks
  tooling such as `pdb`.
- Scripts in the same directory import each other by bare module name; the
  script's own directory is already on `sys.path` when it is run directly.
- Cross-area imports insert the sibling directory explicitly, then import by
  bare name:

```python
ML_DIR = Path(__file__).resolve().parents[2] / "code" / "ml"
if str(ML_DIR) not in sys.path:
    sys.path.insert(0, str(ML_DIR))

from utils import prepare_embeddings  # noqa: E402
```

## Long-running jobs

- **Anything that runs for more than a few minutes is launched through
  `code/utils/run_detached.sh`.** It wraps the command in `setsid` so the job
  gets its own session and reparents to init, surviving the shell that started
  it. Activate `fz` in the calling shell first; the script does not activate
  anything for you.

      code/utils/run_detached.sh loogo \
      python code/ml/run.py evaluate --config code/ml/configs/logistic_esmc600m_loogo.yaml

- **A plain `command &`, and `nohup` on its own, are not enough.** `nohup`
  blocks SIGHUP but not the process-group kill that takes down a session's
  children. A multi-hour evaluation that dies at hour three leaves a hash-keyed
  results directory holding some tasks and not others — which reads as "that
  task was never run" rather than as a failure, and is easy to act on wrongly.
- **Logs and pidfiles land in `data/logs/`** as `<label>.<timestamp>.log` and
  `<label>.pid` (both gitignored). Point `RUN_DETACHED_LOG_DIR` elsewhere if a
  stage wants its log beside its outputs.
- **Never start a second copy of a run that writes the same outputs.** Two
  `run.py evaluate` invocations on one config share a results directory and
  overwrite each other. `run_detached.sh` refuses a label that is already alive;
  for anything launched outside it, check first:

      ps -eo pid,ppid,etime,cmd | grep '[r]un.py evaluate'

- **A truncated log usually means "still running", not "crashed".** Confirm
  against the process table before concluding a stage needs rerunning.

## PSC data transfer

- **Bulk data moves through the data transfer node, `data.bridges2.psc.edu`.
  Never the login node.** This is PSC's documented arrangement and it is not a
  size threshold — there is no payload small enough to justify the login node.

  | host | use | has rsync/scp |
  |---|---|---|
  | `data.bridges2.psc.edu` | every byte of data, in and out | yes |
  | `bridges2.psc.edu` | `git`, `sbatch`, `squeue`, shell | **no** |

- **`rsync: command not found` / `code 127` from the login node means you are on
  the wrong host, not that rsync is unavailable.** `which rsync` finds nothing
  on that node's entire default PATH. The fix is the DTN, not a hand-rolled
  `tar` pipe over ssh. This has been got wrong twice: once by repointing
  `sync_to_psc.sh` at the login node on the grounds that 300 MB did not need the
  DTN, and once by working around the resulting 127 instead of reading it as
  "wrong host".

- **The scripts that already do this correctly:** `code/ml/sync_to_psc.sh`
  (push), `code/ml/fetch_from_psc.sh` (pull),
  `code/structure/make_fold_bundle.sh`, and the transfer steps documented in
  `code/run_pipeline.md`. Copy one of them rather than inventing a route.

- **Neither host accepts a key from this machine**, and the second-factor prompt
  needs a terminal, so scripts do not authenticate. Open a shared SSH master per
  host, once, interactively; the `ControlPath` template expands per host, so the
  same command serves both:

      ssh -MNf -o ControlMaster=yes -o ControlPersist=1h \
        -o ControlPath=/tmp/psc-%r@%h:%p nss97@data.bridges2.psc.edu
      ssh -MNf -o ControlMaster=yes -o ControlPersist=1h \
        -o ControlPath=/tmp/psc-%r@%h:%p bridges2.psc.edu

  Check one with `ssh -o ControlPath=/tmp/psc-%r@%h:%p -O check <host>`.

- **Give `rsync` the ControlPath explicitly** via `-e "ssh -o ControlPath=..."`.
  Otherwise it opens a second connection and prompts, which looks exactly like
  the master not working.

- **The repo has no git remote,** so a commit reaches PSC as a bundle: build it
  with `git bundle create`, send it over the DTN with everything else, then
  `git fetch <bundle>` and `git checkout --detach <sha>` over the *login* node.
  Never `git checkout` on PSC while an array is running — it swaps files under
  live tasks.

## Environment file

- **`.env` is loaded through one mechanism: `code/utils/env.py`.** Call
  `load_project_env()`; do not call `load_dotenv()` directly and do not hand-parse
  the file. Bare `load_dotenv()` resolves against the *current working directory*,
  so it silently finds nothing when a script is run from elsewhere —
  `load_project_env()` always resolves from the repo root.
- **`.env` is optional and holds no secrets.** ESM3-open and ESMC weights are
  public; nothing in the repo requires a token. It carries host-specific
  overrides only — tool paths and cache locations. Document every recognised
  variable in `.env.example`.
- Real environment variables take precedence over the file, so a one-off
  `VAR=... python ...` overrides `.env` without editing it.

## Conda environment

- **One catch-all Python env: `fz`.** Every Python step in the project runs in
  the single `fz` conda environment. The goal is that the repo can say "create
  `fz` from `fz.yaml` and all Python steps work." Do not create per-task Python
  envs; if a package is missing, add it to `fz`, not a new env.
- **Never run bare `pytest` without first establishing which interpreter it
  uses.** On this host, the ambient `/usr/local/bin/pytest` is pytest 4.6 under
  Python 2.7, even though an ambient `python` command may be Python 3. Use the
  project environment explicitly from any shell:

      conda run -n fz python -m pytest <test paths/options>

  After `conda activate fz`, `python -m pytest <test paths/options>` is also
  valid. Prefer the module form so pytest is guaranteed to use the same Python
  interpreter as the project. Before treating syntax, import, or collection
  failures as repository defects, check the interpreter. Pytest is declared in
  `fz.yaml`; do not install or debug the ambient Python 2 copy.
- **One documented exception: `esmfold2`.** ESMFold2 folding
  (`code/structure/fold_esmfold2.py`) runs in its own env, specified by
  `code/structure/esmfold2.yaml`. This is not a convenience: Biohub's fork
  installs under the import name `esm`, which is the same name as
  EvolutionaryScale's `esm==3.2.0` that the ESM3/ESMC feature stages import, so
  one env cannot hold both. It also requires Python 3.12 (`fz` is pinned to
  3.11) and transformers >=4.57.6 (`fz` pins 4.48.1). The exception is kept
  narrow: nothing in that env imports the repo except
  `code/structure/seq_hash.py`, which is stdlib-only so that it can also travel
  to a remote GPU host inside the fold bundle. Add no further per-task envs
  without a conflict of this kind.
- **`fz.yaml` and the `fz` env must stay in lockstep.** Any package you
  `conda install`/`pip install` into `fz` must be added to `fz.yaml` in the same
  change, and vice versa. Treat `fz.yaml` as the source of truth: the env should
  be reproducible with `conda env create -f fz.yaml` (or
  `conda env update -n fz -f fz.yaml`) at any commit.
- **Check BioHPC's catalogue before installing any bioinformatics tool.**
  <https://biohpc.cornell.edu/lab/userguide.aspx?a=software> lists the ~1350
  titles maintained on this cluster (BLAST, GATK, SPAdes, Trinity, AlphaFold,
  MMseqs2, Foldseek, …), each with its own page giving the install path and
  BioHPC-specific run instructions — read that page before running the tool, not
  just before choosing it. A maintained build is the default; a fresh install
  into `fz` or a new env needs a reason the catalogue does not cover.
- **Cluster-maintained tools are run via their official path/env, by design.**
  Citable, BioHPC-installed bioinformatics tools are more robust than
  re-installing them into `fz`, so invoke them as subprocesses from their
  provided environment or pinned binary rather than pulling them into `fz`. Pin
  in `.env` or reference by absolute path, and name them in the relevant
  `methods.md`:
    - MMseqs2 18 — `/programs/mmseqs-{avx2,sse4,gpu}-18/bin/mmseqs`
      (resolved at runtime by `code/funcpred/FP_OG.py` and `code/ml/similarity.py`)
      Note `fz.yaml` also pins `mmseqs2=18`, so an mmseqs sits on `PATH` inside
      `fz`. `code/ml/similarity.py` resolves `FZ_MMSEQS_BIN` → BioHPC build →
      `PATH`, preferring AVX2 on machines whose `/proc/cpuinfo` reports it, per
      BioHPC guidance. `PATH` is last so the binary that runs is the one named in
      Methods; the resolved path is recorded in every run manifest.
    - Foldseek 10 — `/programs/foldseek-10/foldseek` on CPU and
      `/programs/foldseek-gpu-10/foldseek` on a CUDA allocation. Structural
      similarity artifacts record the resolved binary and its version hash.
    - BLAST+ — resolved from `PATH`, and therefore **environment-dependent**.
      `fz` provides blastp 2.17.0; this host also has 2.2.29 (2013) in
      `~/.local/bin`, which wins outside the env. The two are not
      interchangeable: running the orthogroup concordance check against the 2013
      build reported 88% BLAST/MMseqs2 agreement where 2.17.0 reports 98.5%, and
      nothing about the output looked wrong. Anything invoking BLAST must run
      inside `fz` and must record `blastp -version` in its manifest.
  `data/reference/fz_cli_tools.yml` records which command-line tools the repo
  invokes and what was detected locally at the time of the audit. This applies
  only to full external tools; ordinary Python libraries always go in `fz`.
