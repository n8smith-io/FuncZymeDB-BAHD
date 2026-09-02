"""The temporal train/holdout partition, verified against Crossref.

The partition used to use source provenance as a temporal proxy: an enzyme was
held out when every non-NA ``row_index`` started with ``3``. Prefix 3 actually
denotes records gathered manually after the original FuncFetch retrieval; it
is not a publication-date boundary. Resolving all 242 citation DOIs in BAHDv8
through Crossref found five publications sitting in the post-cutoff bucket that
predate the cutoff by between five weeks and fourteen years, including a 2010
*J. Nat. Prod.* paper. Five of the 28 held-out enzymes were therefore not
prospective at all.

So the rule is now a date, checked against the literature:

    an enzyme is held out only if **every** publication reporting any of its
    activities appeared after the cutoff.

Any pre-cutoff evidence puts the enzyme in training, even when later
publications report further activities for it. The unit of leakage is the
*sequence*: once a sequence has been characterized and published, a model
trained afterwards may have learned from it, and a later paper reporting an
additional activity does not undo that. Enzymes in this position are recorded as
``train_mixed`` and reported, because their post-cutoff activities are not
evaluated prospectively and a reader should be told so.

The result is written once to a locked artifact, ``data/ml/holdout_partition.json``,
which both evaluation arms read. Neither ``code/ml/data.py`` nor
``code/funcpred/FP_OG.py`` reimplements the rule -- if they did, the head-to-head
comparison could silently start measuring the difference between two exclusion
rules rather than between two methods. This is the same single-definition
discipline ``similarity.PID_PARAMS`` applies to percent identity.

Regenerate (network access required; DOI dates are cached, so a rerun is cheap):

python code/ml/holdout.py --db data/database/BAHDv8.pfam.json

Verify an existing artifact against the current DB without touching the network:

python code/ml/holdout.py --db data/database/BAHDv8.pfam.json --check
"""

from __future__ import annotations

import argparse
import hashlib
import json
import sys
import time
import urllib.error
import urllib.parse
import urllib.request
from datetime import date
from pathlib import Path
from typing import Any, Dict, Iterable, List, Optional, Sequence, Tuple

REPO_ROOT = Path(__file__).resolve().parents[2]

PARTITION_PATH = REPO_ROOT / "data" / "ml" / "holdout_partition.json"
CROSSREF_CACHE = REPO_ROOT / "data" / "ml" / "crossref_dates.json"

#: Literature cutoff. Not a guess: over the 242 DOIs in BAHDv8 the latest
#: pre-cutoff publication is 2024-04-29 and the earliest genuinely post-cutoff
#: one is 2024-05-30, so any date in that gap partitions the corpus identically.
#: Pinned rather than re-derived per run, because a cutoff that moves with the
#: data is not a cutoff.
DEFAULT_CUTOFF = "2024-05-01"

CROSSREF_API = "https://api.crossref.org/works/"
CONTACT = "99natsmith@gmail.com"

STATUS_HOLDOUT = "holdout"
STATUS_TRAIN = "train"
STATUS_TRAIN_MIXED = "train_mixed"

SCHEMA_VERSION = 1


class CrossrefError(RuntimeError):
    """A DOI could not be resolved. Fatal: an undated citation cannot be judged."""


class StalePartition(RuntimeError):
    """The locked artifact does not describe the database being loaded."""


# -- citation extraction -------------------------------------------------


def citation_dois(db: Dict[str, Any]) -> Dict[str, List[str]]:
    """``{enzyme_id: [doi, ...]}`` over citations carrying real evidence.

    A citation with no usable ``row_index`` contributes no activity, so it is
    not evidence and must not date the enzyme.
    """
    out: Dict[str, List[str]] = {}
    for enzyme_id, info in db["enzymes"].items():
        dois: List[str] = []
        for citation in info.get("citations") or []:
            rows = citation.get("row_index") or []
            if isinstance(rows, str):
                rows = [rows]
            if not any(str(r).strip() not in ("", "NA") for r in rows):
                continue
            doi = str(citation.get("DOI") or "").strip()
            if doi and doi != "NA" and doi not in dois:
                dois.append(doi)
        out[enzyme_id] = dois
    return out


# -- Crossref ------------------------------------------------------------


def _earliest_date(message: Dict[str, Any]) -> Optional[List[int]]:
    """Earliest date Crossref reports for a work, as ``[y, m, d]``.

    Crossref carries several dates that disagree -- ``issued`` is often the
    print issue, which can trail online publication by months. The earliest is
    taken deliberately: the question is when the activity first became public,
    and taking the earliest can only ever move an enzyme *out* of the holdout,
    which is the conservative direction for a leakage check.
    """
    best: Optional[Tuple[int, int, int]] = None
    for key in ("issued", "published-print", "published-online", "created"):
        parts = (message.get(key) or {}).get("date-parts") or []
        if not parts or not parts[0] or parts[0][0] is None:
            continue
        padded = list(parts[0]) + [1, 1]
        candidate = (int(padded[0]), int(padded[1] or 1), int(padded[2] or 1))
        if best is None or candidate < best:
            best = candidate
    return list(best) if best else None


def resolve_dois(
    dois: Iterable[str],
    *,
    cache_path: Path = CROSSREF_CACHE,
    refresh: bool = False,
    sleep: float = 0.15,
) -> Dict[str, Dict[str, Any]]:
    """Resolve DOIs to publication dates, caching to disk.

    The cache is the reason this is cheap to rerun and the reason a rebuild does
    not depend on Crossref being reachable. It is keyed by DOI only, so it stays
    valid across database versions.
    """
    cache: Dict[str, Dict[str, Any]] = {}
    if cache_path.exists() and not refresh:
        cache = json.loads(cache_path.read_text())

    wanted = sorted(set(dois))
    missing = [d for d in wanted if d not in cache]
    if missing:
        print(f"resolving {len(missing)} DOI(s) via Crossref", file=sys.stderr)
    for i, doi in enumerate(missing, start=1):
        url = f"{CROSSREF_API}{urllib.parse.quote(doi, safe='')}?mailto={CONTACT}"
        try:
            with urllib.request.urlopen(url, timeout=30) as response:
                message = json.load(response)["message"]
        except (urllib.error.URLError, OSError, ValueError, KeyError) as exc:
            raise CrossrefError(
                f"could not resolve DOI {doi!r}: {type(exc).__name__}: {exc}. "
                "An undated citation cannot be placed relative to the cutoff, so "
                "the partition is not built rather than built on a guess."
            ) from exc
        cache[doi] = {
            "date": _earliest_date(message),
            "title": (message.get("title") or [""])[0],
            "container": (message.get("container-title") or [""])[0],
            "type": message.get("type", ""),
        }
        if cache[doi]["date"] is None:
            raise CrossrefError(f"Crossref returned no usable date for {doi!r}")
        if i % 25 == 0:
            cache_path.parent.mkdir(parents=True, exist_ok=True)
            cache_path.write_text(json.dumps(cache, indent=1, sort_keys=True))
        time.sleep(sleep)

    cache_path.parent.mkdir(parents=True, exist_ok=True)
    cache_path.write_text(json.dumps(cache, indent=1, sort_keys=True))
    return {d: cache[d] for d in wanted}


# -- classification ------------------------------------------------------


def _as_date(parts: Sequence[int]) -> date:
    return date(int(parts[0]), int(parts[1]), int(parts[2]))


def classify(
    db: Dict[str, Any],
    dates: Dict[str, Dict[str, Any]],
    cutoff: date,
) -> Dict[str, Dict[str, Any]]:
    """Per-enzyme partition status and the evidence behind it.

    An enzyme with no dated evidence at all is training: absence of a citation
    is not proof of recency, and defaulting the other way would quietly inflate
    the holdout.
    """
    records: Dict[str, Dict[str, Any]] = {}
    for enzyme_id, dois in citation_dois(db).items():
        dated = [(_as_date(dates[d]["date"]), d) for d in dois if d in dates]
        dated.sort()
        pre = [d for d, _ in dated if d < cutoff]
        post = [d for d, _ in dated if d >= cutoff]
        if not dated:
            status = STATUS_TRAIN
        elif pre and post:
            status = STATUS_TRAIN_MIXED
        elif pre:
            status = STATUS_TRAIN
        else:
            status = STATUS_HOLDOUT
        records[enzyme_id] = {
            "status": status,
            "earliest": dated[0][0].isoformat() if dated else None,
            "latest": dated[-1][0].isoformat() if dated else None,
            "n_pre_cutoff": len(pre),
            "n_post_cutoff": len(post),
            "dois": [{"doi": d, "date": dt.isoformat()} for dt, d in dated],
        }
    return records


def build_partition(
    db: Dict[str, Any],
    db_path: Path | str,
    *,
    cutoff: str = DEFAULT_CUTOFF,
    refresh: bool = False,
) -> Dict[str, Any]:
    """Resolve every citation and produce the locked partition artifact."""
    all_dois = {d for dois in citation_dois(db).values() for d in dois}
    dates = resolve_dois(all_dois, refresh=refresh)
    records = classify(db, dates, date.fromisoformat(cutoff))

    by_status: Dict[str, List[str]] = {
        STATUS_HOLDOUT: [],
        STATUS_TRAIN: [],
        STATUS_TRAIN_MIXED: [],
    }
    for enzyme_id, record in sorted(records.items()):
        by_status[record["status"]].append(enzyme_id)

    return {
        "schema_version": SCHEMA_VERSION,
        "cutoff": cutoff,
        "db_path": str(db_path),
        "db_sha256": sha256_of(db_path),
        "generated_by": "code/ml/holdout.py",
        "rule": (
            "An enzyme is held out only if every publication reporting any of "
            "its activities appeared on or after the cutoff. Any pre-cutoff "
            "evidence puts it in training, because the unit of leakage is the "
            "sequence: a later paper adding an activity does not un-publish the "
            "sequence. Such enzymes are recorded as train_mixed."
        ),
        "counts": {k: len(v) for k, v in by_status.items()},
        "holdout_ids": by_status[STATUS_HOLDOUT],
        "train_mixed_ids": by_status[STATUS_TRAIN_MIXED],
        "enzymes": records,
    }


def sha256_of(path: Path | str) -> str:
    digest = hashlib.sha256()
    with open(path, "rb") as handle:
        for chunk in iter(lambda: handle.read(1 << 20), b""):
            digest.update(chunk)
    return digest.hexdigest()


# -- reading -------------------------------------------------------------


def load_partition(path: Path | str = PARTITION_PATH) -> Dict[str, Any]:
    partition = json.loads(Path(path).read_text())
    if partition.get("schema_version") != SCHEMA_VERSION:
        raise StalePartition(
            f"{path} is schema {partition.get('schema_version')!r}, expected "
            f"{SCHEMA_VERSION}. Regenerate with code/ml/holdout.py."
        )
    return partition


def assert_partition_current(db: Dict[str, Any], partition: Dict[str, Any]) -> None:
    """Fail loudly if the artifact predates the database it is being used with.

    A stale partition is the failure mode worth catching: it looks like a
    working run and silently evaluates the wrong enzymes.
    """
    described = set(partition["enzymes"])
    actual = set(db["enzymes"])
    if described != actual:
        missing = sorted(actual - described)[:5]
        extra = sorted(described - actual)[:5]
        raise StalePartition(
            f"{PARTITION_PATH} describes {len(described)} enzymes but the database "
            f"has {len(actual)}. Not in the artifact: {missing}. Not in the DB: "
            f"{extra}. Regenerate with code/ml/holdout.py."
        )


def partition_ids(
    db: Dict[str, Any],
    path: Path | str = PARTITION_PATH,
) -> Tuple[List[str], List[str]]:
    """``(holdout_ids, train_mixed_ids)`` from the locked artifact.

    This is the function both arms call. It validates against the database on
    every load so the artifact cannot drift out from under a run.
    """
    partition = load_partition(path)
    assert_partition_current(db, partition)
    return list(partition["holdout_ids"]), list(partition["train_mixed_ids"])


# -- CLI -----------------------------------------------------------------


def _report(partition: Dict[str, Any]) -> None:
    counts = partition["counts"]
    print(f"cutoff {partition['cutoff']}")
    print(
        f"  holdout={counts[STATUS_HOLDOUT]}  "
        f"train={counts[STATUS_TRAIN]}  train_mixed={counts[STATUS_TRAIN_MIXED]}"
    )
    if partition["train_mixed_ids"]:
        print("\ntrain_mixed (pre-cutoff evidence, plus later activities):")
        for enzyme_id in partition["train_mixed_ids"]:
            record = partition["enzymes"][enzyme_id]
            print(f"  {enzyme_id}  {record['earliest']} .. {record['latest']}")
    print("\nheld out:")
    for enzyme_id in partition["holdout_ids"]:
        print(f"  {enzyme_id}  {partition['enzymes'][enzyme_id]['earliest']}")


def main(argv: Optional[Sequence[str]] = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--db", required=True, help="database JSON snapshot")
    parser.add_argument("--cutoff", default=DEFAULT_CUTOFF, help="ISO date")
    parser.add_argument("--out", default=str(PARTITION_PATH))
    parser.add_argument(
        "--refresh", action="store_true", help="ignore the cached Crossref dates"
    )
    parser.add_argument(
        "--check",
        action="store_true",
        help="validate the existing artifact against --db and exit non-zero on drift",
    )
    args = parser.parse_args(argv)

    db = json.loads(Path(args.db).read_text())

    if args.check:
        partition = load_partition(args.out)
        assert_partition_current(db, partition)
        if partition["cutoff"] != args.cutoff:
            print(
                f"cutoff drift: artifact {partition['cutoff']!r} vs requested "
                f"{args.cutoff!r}",
                file=sys.stderr,
            )
            return 1
        if partition["db_sha256"] != sha256_of(args.db):
            print(
                "[WARNING] database content hash differs from the one the "
                "partition was built against; the enzyme set still matches.",
                file=sys.stderr,
            )
        _report(partition)
        return 0

    partition = build_partition(db, args.db, cutoff=args.cutoff, refresh=args.refresh)
    out = Path(args.out)
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(partition, indent=1, sort_keys=False))
    _report(partition)
    print(f"\nwrote {out}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
