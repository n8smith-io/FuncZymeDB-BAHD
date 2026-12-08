"""Per-query PF02458 screening and selection of characterized BAHD alignments."""
import subprocess
import tempfile
from pathlib import Path


def pfam_check(fasta, profile, cpu=2):
    """Return every query ID and its full-sequence P-value, or None below GA."""
    values = {}
    with open(fasta) as handle:
        for line in handle:
            if line.startswith(">"):
                fields = line[1:].split()
                if not fields or fields[0] in values:
                    raise ValueError("Each FASTA record needs a unique, nonempty identifier.")
                values[fields[0]] = None
    if not values:
        raise ValueError("No FASTA records found.")
    with tempfile.TemporaryDirectory() as tmp:
        domains = Path(tmp) / "domains.tbl"
        # With a target search space of one, the full-sequence E-value equals
        # HMMER's per-target P-value, independent of the other submitted queries.
        subprocess.run(
            ["hmmsearch", "--cut_ga", "-Z", "1", "--cpu", str(cpu), "--noali",
             "--domtblout", str(domains), "-o", "/dev/null", str(profile), str(fasta)],
            check=True,
        )
        with domains.open() as handle:
            for line in handle:
                if not line.startswith("#") and line.strip():
                    fields = line.split()
                    values[fields[0]] = fields[6]
    return values


def matching_og(query_og, hit_og):
    """Return whether both IDs denote the same known orthogroup."""
    return query_og not in (None, "", "NA") and query_og == hit_og


def hit_warning(query_og, hit_og):
    """Explain why a hit cannot be presented as a within-orthogroup match."""
    if matching_og(query_og, hit_og):
        return ""
    if query_og in (None, "", "NA"):
        return "⚠ Query has no mapped OG"
    if hit_og in (None, "", "NA"):
        return "⚠ Characterized hit has no mapped OG"
    return "⚠ Characterized hit is outside the query OG"


def select_characterized_hits(hits, query_og, group_of):
    """Retain within-OG hits and better neighbors, or one unrestricted hit."""
    if not hits:
        return []
    within_ids = {h["hit_id"] for h in hits if matching_og(query_og, group_of.get(h["hit_id"]))}
    if not within_ids:
        def rank(hit):
            return -float(hit["pident"]), float(hit["evalue"]), hit["hit_id"]

        return [min(hits, key=rank)]
    ordered = sorted(hits, key=lambda h: (
        -float(h["pident"]), -float(h["bitscore"]), float(h["evalue"]), h["hit_id"]
    ))
    cutoff = min(float(h["pident"]) for h in ordered if h["hit_id"] in within_ids)
    return [h for h in ordered if h["hit_id"] in within_ids or float(h["pident"]) > cutoff]
