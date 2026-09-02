#!/usr/bin/env python3
"""
00_fetch_structures.py

Replacement for archive_ML/prediction_results/FP_1_get_struc.py.
This revision reads separate FASTA files for the characterized/deduplicated DB
sequences and the uncharacterized BAHD sequences, selects sequences by
BINOMIAL_NAME, copies characterized structures, de-duplicates uncharacterized
sequences against characterized ones, and fetches structures for only the novel
sequences. All outputs are organized under species-specific folders in a
dedicated prediction structures directory.

TODO: this script keeps `--funcpred_structures_dir` separate from the
characterized `--structures_dir`, so a sequence that is uncharacterized now and
characterized later gets folded twice. Once the structure store is
content-addressed by sequence hash (see the TODO in `code/structure/methods.md`),
both stages should read and write one shared store and the de-duplication here
becomes a manifest lookup. Fetching is also superseded by folding everything
locally with ESMFold2.

Usage:
    python code/ml/prediction/00_fetch_structures.py \
        --char_fasta data/database/BAHDv8.pfam.fa \
        --unchar_fasta data/orthology/unchar_BAHD.fa \
        --enzyme_db data/database/BAHDv8.pfam.og.struct.json \
        --species_lineages data/orthology/BAHDv8_species_lineages.tsv \
        --structures_dir data/structure/BAHDv8_struct \
        --funcpred_structures_dir data/structure/unchar_structures \
        --fetch_structures_log data/ml/prediction/fetch_unchar_structures.log \
        --species_file data/ml/prediction_species.txt \
        --retrieval_scope selected \
        --resolution_order uniprot_first \
        --ncbi_email nss97@cornell.edu \
        --person NS
    # Optional:
    #   --retrieval_scope selected  # only retrieve structures for --species/--species_file entries
    #   --species_file data/ml/prediction_species.txt  # focus species list for downstream summaries/figures
    #   --species_summary_only  # skip fetching for novel sequences; only copy characterized structures
"""

from __future__ import annotations

import argparse
import concurrent.futures
import csv
import hashlib
import json
import os
import re
import shutil
import sys
import time
from collections import defaultdict
from dataclasses import dataclass
from datetime import datetime
from io import StringIO
from pathlib import Path
from typing import Dict, Iterable, List, Mapping, Optional, Sequence, Set, Tuple
from urllib import request as urlrequest, error as urlerror

import requests
from Bio import SeqIO
from Bio.Blast import NCBIWWW, NCBIXML
from requests.adapters import HTTPAdapter, Retry

REPO_ROOT = Path(__file__).resolve().parents[3]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

STRUCTURE_DIR = REPO_ROOT / "code" / "structure"
if str(STRUCTURE_DIR) not in sys.path:
    sys.path.insert(0, str(STRUCTURE_DIR))

from common import append_prediction_log
from build_structure_database import find_uniprot_by_genbank as resolve_uniprot_from_genbank

NA = "NA"
API_URL = "https://rest.uniprot.org"
UNIPROT_SEARCH_FIELDS = "accession,gene_primary,organism_name"

retries = Retry(total=5, backoff_factor=0.25, status_forcelist=[500, 502, 503, 504])
session = requests.Session()
session.mount("https://", HTTPAdapter(max_retries=retries))

UNIPROT_ENTRY_CACHE: Dict[str, Optional[dict]] = {}
UNIPROT_IDENTICAL_CACHE: Dict[str, Tuple[List[str], List[str]]] = {}
UNIPROT_SEQUENCE_CACHE: Dict[str, Optional[str]] = {}


@dataclass
class UniProtResolution:
    accession: str
    provenance: str


# ---------------------------------------------------------------------------
# Structure download helper copies (from code/structure/build_structure_database.py)
# ---------------------------------------------------------------------------
def load_enzyme_db(path: str) -> dict:
    with open(path, "r", encoding="utf-8") as handle:
        return json.load(handle)


def ensure_dir(path: str) -> None:
    if not os.path.isdir(path):
        os.makedirs(path, exist_ok=True)


def _strip_terminal_stop(seq: str) -> str:
    return seq.rstrip("*")


def _normalize_sequence(seq: str) -> str:
    normalized = "".join(seq.split()).upper()
    return _strip_terminal_stop(normalized)


def check_response(response) -> None:
    response.raise_for_status()


def get_pdb_ids_from_uniprot(up_acc: str) -> List[str]:
    url = (
        "https://rest.uniprot.org/uniprotkb/search?"
        f"query=accession:{up_acc}&fields=xref_pdb&format=tsv"
    )
    try:
        with urlrequest.urlopen(url, timeout=10) as resp:
            text = resp.read().decode()
    except Exception:
        return []
    lines = text.strip().splitlines()
    if len(lines) < 2:
        return []
    parts = lines[1].split("\t")
    if len(parts) < 2 or not parts[1].strip():
        return []
    return [p.strip() for p in parts[1].split(";") if p.strip()]



def fetch_uniprot_entry(accession: str) -> Optional[dict]:
    accession = accession.strip()
    if not accession:
        return None
    cached = UNIPROT_ENTRY_CACHE.get(accession)
    if cached is not None:
        return cached
    url = f"{API_URL}/uniprotkb/{accession}.json"
    try:
        response = session.get(url, timeout=15)
    except requests.RequestException:
        UNIPROT_ENTRY_CACHE[accession] = None
        return None
    if response.status_code == 404:
        UNIPROT_ENTRY_CACHE[accession] = None
        return None
    try:
        check_response(response)
    except Exception:
        UNIPROT_ENTRY_CACHE[accession] = None
        return None
    try:
        data = response.json()
    except ValueError:
        data = None
    UNIPROT_ENTRY_CACHE[accession] = data
    return data


def get_identical_uniprot_ids(accession: str, limit: int = 100) -> Tuple[List[str], List[str]]:
    """Return (reviewed_ids, other_ids) sharing 100% identity with accession."""
    accession = accession.strip()
    if not accession:
        return ([], [])
    cached = UNIPROT_IDENTICAL_CACHE.get(accession)
    if cached is not None:
        return cached
    entry = fetch_uniprot_entry(accession)
    if not entry:
        UNIPROT_IDENTICAL_CACHE[accession] = ([], [])
        return ([], [])
    uni_parc = entry.get("uniParcId")
    if not uni_parc and isinstance(entry, dict):
        extra_attrs = entry.get("extraAttributes")
        if isinstance(extra_attrs, dict):
            uni_parc = extra_attrs.get("uniParcId")
    if not uni_parc:
        print(f"[DEBUG]   → No UniParc ID available for {accession}")
        UNIPROT_IDENTICAL_CACHE[accession] = ([], [])
        return ([], [])
    url = f"{API_URL}/uniparc/{uni_parc}.json"
    print(f"[DEBUG] Querying UniParc for identical accessions: {url}")
    try:
        response = session.get(url, timeout=20)
    except requests.RequestException as exc:
        print(f"[DEBUG]   → UniParc request failed for {accession}: {exc}")
        UNIPROT_IDENTICAL_CACHE[accession] = ([], [])
        return ([], [])
    if response.status_code == 404:
        print(f"[DEBUG]   → UniParc record not found for {accession} ({uni_parc})")
        UNIPROT_IDENTICAL_CACHE[accession] = ([], [])
        return ([], [])
    try:
        check_response(response)
    except Exception:
        UNIPROT_IDENTICAL_CACHE[accession] = ([], [])
        return ([], [])
    try:
        payload = response.json()
    except ValueError:
        payload = {}

    reviewed_active: List[str] = []
    reviewed_inactive: List[str] = []
    others_active: List[str] = []
    others_inactive: List[str] = []

    accession_upper = accession.upper()
    cross_refs = payload.get("uniParcCrossReferences") if isinstance(payload, dict) else []
    for xref in cross_refs or []:
        if not isinstance(xref, dict):
            continue
        database = xref.get("database", "") or ""
        if not database.startswith("UniProtKB/"):
            continue
        acc = xref.get("id")
        if not acc:
            continue
        acc_upper = acc.upper()
        if acc_upper == accession_upper:
            continue
        is_reviewed = "Swiss-Prot" in database
        is_active = bool(xref.get("active", False))
        if is_reviewed and is_active:
            reviewed_active.append(acc)
        elif is_reviewed:
            reviewed_inactive.append(acc)
        elif is_active:
            others_active.append(acc)
        else:
            others_inactive.append(acc)
        if (
            len(reviewed_active)
            + len(reviewed_inactive)
            + len(others_active)
            + len(others_inactive)
            >= limit
        ):
            break

    reviewed = reviewed_active + reviewed_inactive
    others = others_active + others_inactive
    print(
        f"[DEBUG]   → Identical UniProt accessions for {accession}: "
        f"{len(reviewed)} reviewed, {len(others)} unreviewed"
    )
    UNIPROT_IDENTICAL_CACHE[accession] = (reviewed, others)
    return reviewed, others


def build_prioritized_accessions(primary: Optional[str], reviewed: List[str], others: List[str]) -> List[str]:
    ordered: List[str] = []
    seen: Set[str] = set()

    def _add(acc: Optional[str]) -> None:
        if not acc:
            return
        acc_upper = acc.upper()
        if acc_upper in seen:
            return
        seen.add(acc_upper)
        ordered.append(acc)

    _add(primary)
    for acc in reviewed:
        _add(acc)
    for acc in others:
        _add(acc)
    return ordered


def download_file_via_requests(url: str, destination: str, timeout: int = 30) -> bool:
    try:
        response = session.get(url, timeout=timeout, allow_redirects=True)
    except requests.RequestException as exc:
        print(f"[DEBUG]   → Request error for {url}: {exc}")
        return False
    if response.status_code != 200:
        print(f"[DEBUG]   → Received status {response.status_code} for {url}")
        return False
    try:
        with open(destination, "wb") as fh:
            fh.write(response.content)
        return True
    except OSError as exc:
        print(f"[DEBUG]   → Failed to write file {destination}: {exc}")
        return False


def download_alphafold_model(accession: str, dest_folder: str) -> Optional[str]:
    if not accession:
        return None
    api_url = f"https://alphafold.ebi.ac.uk/api/prediction/{accession}"
    print(f"[DEBUG] Querying AlphaFold API: {api_url}")
    try:
        response = session.get(api_url, timeout=15)
    except requests.Timeout:
        return None
    except requests.RequestException:
        return None
    if response.status_code in (400, 404):
        return None
    if response.status_code != 200:
        return None
    try:
        payload = response.json()
    except ValueError:
        return None
    if not isinstance(payload, list) or not payload:
        return None
    entry = payload[0] if isinstance(payload[0], dict) else None
    if not entry:
        return None
    pdb_url = entry.get("pdbUrl")
    if not pdb_url:
        return None
    filename = os.path.basename(pdb_url) or f"AF-{accession}.pdb"
    destination = os.path.join(dest_folder, filename)
    print(f"[DEBUG]   → Downloading AlphaFold PDB: {pdb_url}")
    if download_file_via_requests(pdb_url, destination):
        return destination
    return None


def download_swissmodel_structure(accession: str, dest_folder: str) -> Optional[str]:
    if not accession:
        return None
    url = f"https://swissmodel.expasy.org/repository/uniprot/{accession}.pdb"
    filename = f"SWISSMODEL-{accession}.pdb"
    destination = os.path.join(dest_folder, filename)
    print(f"[DEBUG] Querying SWISS-MODEL repository: {url}")
    if download_file_via_requests(url, destination, timeout=30):
        return destination
    return None


def ensure_additional_metadata(enz_entry: dict) -> Dict[str, object]:
    additional = enz_entry.get("additional_metadata")
    if not isinstance(additional, dict):
        additional = {}
        enz_entry["additional_metadata"] = additional
    return additional


def record_uniprot_resolution(
    enz_entry: dict,
    seq_ids: Dict[str, str],
    accession: str,
    source: str,
    gene_match: bool,
    species_match: bool,
) -> UniProtResolution:
    seq_ids["UNIPROT_ID"] = accession
    additional = ensure_additional_metadata(enz_entry)
    additional["UNIPROT_ID_SOURCE"] = source
    additional["UNIPROT_GENE_MATCH"] = gene_match
    additional["UNIPROT_SPECIES_MATCH"] = species_match
    return UniProtResolution(accession=accession, provenance=source)


def extract_gene_id(fasta_id: Optional[str]) -> Optional[str]:
    if not fasta_id:
        return None
    token = fasta_id.rsplit("_", 1)[-1].strip()
    return token or None


def extract_species_token(species_name: Optional[str]) -> Optional[str]:
    if not species_name:
        return None
    parts = species_name.strip().split()
    if len(parts) < 2:
        return None
    return parts[1].lower()


def get_uniprot_species_name(accession: str) -> Optional[str]:
    entry = fetch_uniprot_entry(accession)
    if not entry:
        return None
    organism = entry.get("organism")
    if isinstance(organism, dict):
        name = organism.get("scientificName") or organism.get("commonName")
        if name:
            return name
    return None


def species_name_matches(target_token: Optional[str], organism_name: Optional[str]) -> bool:
    if not target_token or not organism_name:
        return False
    return target_token in organism_name.lower()


def evaluate_species_priority(
    accession: str,
    target_species_token: Optional[str],
) -> Tuple[Optional[str], bool]:
    species_name = get_uniprot_species_name(accession)
    is_match = species_name_matches(target_species_token, species_name)
    return species_name, is_match


def fetch_uniprot_sequence(accession: str) -> Optional[str]:
    accession = (accession or "").strip()
    if not accession:
        return None
    cached = UNIPROT_SEQUENCE_CACHE.get(accession)
    if cached is not None:
        return cached
    url = f"{API_URL}/uniprotkb/{accession}.fasta"
    try:
        response = session.get(url, timeout=20)
    except requests.RequestException:
        UNIPROT_SEQUENCE_CACHE[accession] = None
        return None
    if response.status_code != 200:
        UNIPROT_SEQUENCE_CACHE[accession] = None
        return None
    text = response.text.strip()
    if not text:
        UNIPROT_SEQUENCE_CACHE[accession] = None
        return None
    try:
        record = next(SeqIO.parse(StringIO(text), "fasta"))
    except StopIteration:
        UNIPROT_SEQUENCE_CACHE[accession] = None
        return None
    normalized = _normalize_sequence(str(record.seq))
    UNIPROT_SEQUENCE_CACHE[accession] = normalized
    return normalized


def search_uniparc_entries(gene_id: Optional[str], size: int = 20) -> List[dict]:
    if not gene_id:
        return []
    variants = generate_gene_id_variants(gene_id)
    seen_upi: Set[str] = set()
    collected: List[dict] = []
    for variant in variants:
        print(f"[UniParc] Searching for gene ID '{variant}'...")
        params = {"query": variant, "size": size, "format": "json"}
        try:
            response = session.get(f"{API_URL}/uniparc/search", params=params, timeout=25)
        except requests.RequestException:
            print(f"[UniParc]   → Request failed for '{variant}'")
            continue
        if response.status_code != 200:
            print(f"[UniParc]   → Received status {response.status_code} for '{variant}'")
            continue
        try:
            payload = response.json()
        except ValueError:
            print(f"[UniParc]   → Invalid JSON when searching '{variant}'")
            continue
        results = payload.get("results")
        if not isinstance(results, list) or not results:
            print(f"[UniParc]   → No entries found for '{variant}'")
            continue
        added = 0
        for entry in results:
            if not isinstance(entry, dict):
                continue
            upi = entry.get("uniParcId")
            if not upi or upi in seen_upi:
                continue
            seen_upi.add(upi)
            collected.append(entry)
            added += 1
        if added:
            print(f"[UniParc]   → Added {added} UniParc entries from variant '{variant}'")
    if not collected:
        print(f"[UniParc]   → No matches across variants for '{gene_id}'")
    return collected


def generate_gene_id_variants(gene_id: str) -> List[str]:
    gene_id = gene_id.strip()
    if not gene_id:
        return []
    variants: List[str] = []
    seen: Set[str] = set()

    def add(value: Optional[str]) -> None:
        if not value:
            return
        cleaned = value.strip()
        # Only keep variants that still mix letters/numbers to avoid overly-generic tokens.
        if cleaned and cleaned not in seen and any(ch.isalpha() for ch in cleaned) and any(ch.isdigit() for ch in cleaned):
            seen.add(cleaned)
            variants.append(cleaned)

    add(gene_id)
    if "." in gene_id:
        parts = gene_id.split(".")
        if len(parts) > 1:
            trimmed = ".".join(parts[:-1])
            add(trimmed)  # e.g., Glyma.08G312000
            # If trimming leaves only the prefix without digits, use a dotless version of the trimmed string.
            if not (any(ch.isalpha() for ch in trimmed) and any(ch.isdigit() for ch in trimmed)):
                add(trimmed.replace(".", ""))
        add(gene_id.replace(".", ""))  # e.g., Glyma08G3120001
    if "-" in gene_id:
        dash_parts = gene_id.split("-")
        while len(dash_parts) > 1:
            dash_parts = dash_parts[:-1]
            add("-".join(dash_parts))
    # Add a version without separators for permissive matches.
    add(gene_id.replace("-", "").replace(".", ""))
    return variants


def find_uniprot_matches(gene_id: Optional[str], sequence: str) -> List[str]:
    normalized_sequence = _normalize_sequence(sequence)
    matches: List[str] = []
    seen: Set[str] = set()
    entries = search_uniparc_entries(gene_id)
    for entry in entries:
        upi = entry.get("uniParcId") or "NA"
        refs = entry.get("uniProtKBAccessions")
        if not isinstance(refs, list) or not refs:
            print(f"[UniParc]   → UniParc {upi} has no UniProtKB accessions to evaluate.")
            continue
        confirmed: List[str] = []
        unverified: List[str] = []
        checked = 0
        for accession in refs:
            if not accession:
                continue
            acc_upper = accession.upper()
            if acc_upper in seen:
                continue
            seq = fetch_uniprot_sequence(accession)
            if seq:
                checked += 1
                if seq == normalized_sequence:
                    confirmed.append(accession)
                else:
                    print(
                        f"[UniParc]   → UniParc {upi} / {accession} sequence differs from query; rejecting."
                    )
            else:
                print(
                    f"[UniParc]   → UniParc {upi} / {accession} FASTA unavailable; will defer identity "
                    "decision and attempt downstream structure retrieval."
                )
                unverified.append(accession)
        if confirmed:
            print(
                f"[UniParc]   → UniParc {upi} provided {len(confirmed)} confirmed identical accession(s)."
            )
            for accession in confirmed:
                acc_upper = accession.upper()
                if acc_upper not in seen:
                    seen.add(acc_upper)
                    matches.append(accession)
        if unverified:
            print(
                f"[UniParc]   → UniParc {upi} had {len(unverified)} accession(s) without sequences; "
                "including them for downstream evaluation."
            )
            for accession in unverified:
                acc_upper = accession.upper()
                if acc_upper not in seen:
                    seen.add(acc_upper)
                    matches.append(accession)
        if not confirmed and not unverified:
            print(
                f"[UniParc]   → UniParc {upi} had {checked} accession(s) checked but none were identical."
            )
    if not matches and entries:
        print(
            f"[UniParc]   → UniParc search located {len(entries)} entries for '{gene_id}', "
            "but none yielded confirmed or unverified accessions."
        )
    return matches


def _query_uniprotkb(token: str, target_species: Optional[str], size: int = 50) -> List[dict]:
    # Simplified search: use the token directly, no gene/organism qualifiers.
    params = {
        "query": token,
        "format": "json",
        "size": size,
        "fields": UNIPROT_SEARCH_FIELDS,
    }
    print(f"[UniProtKB] Searching query='{token}'")
    try:
        response = session.get(f"{API_URL}/uniprotkb/search", params=params, timeout=20)
    except requests.RequestException as exc:
        print(f"[UniProtKB]   → Request failed: {exc}")
        return []
    if response.status_code != 200:
        print(f"[UniProtKB]   → Status {response.status_code} for query '{token}'")
        return []
    try:
        payload = response.json()
    except ValueError:
        print(f"[UniProtKB]   → Invalid JSON for query '{token}'")
        return []
    hits = payload.get("results")
    if isinstance(hits, list):
        return hits
    return []


def _extract_accession(entry: dict) -> Optional[str]:
    acc = entry.get("primaryAccession") or entry.get("accession")
    return acc or None


def find_uniprotkb_by_gene(
    gene_id: Optional[str],
    sequence: str,
    target_species: Optional[str],
    size: int = 50,
) -> List[Tuple[str, bool, Optional[str]]]:
    """Search UniProtKB directly using gene name variants; return (accession, gene_match, species_name)."""
    if not gene_id:
        return []
    normalized_sequence = _normalize_sequence(sequence)
    variants = generate_gene_id_variants(gene_id)
    if not variants:
        return []
    candidates: List[Tuple[int, int, str, bool, Optional[str]]] = []  # (species_priority, gene_priority, accession, gene_match, species_name)
    seen: Set[str] = set()
    source_tokens = extract_numeric_tokens(gene_id)
    for variant in variants:
        entries = _query_uniprotkb(variant, target_species, size=size)
        if not entries:
            continue
        for entry in entries:
            accession = _extract_accession(entry)
            if not accession:
                continue
            acc_upper = accession.upper()
            if acc_upper in seen:
                continue
            seq = fetch_uniprot_sequence(accession)
            if not seq or seq != normalized_sequence:
                continue
            species_name = None
            organism_block = entry.get("organism")
            if isinstance(organism_block, dict):
                species_name = organism_block.get("scientificName") or organism_block.get("commonName")
            species_match = species_name_matches(
                extract_species_token(target_species),
                species_name,
            )
            gene_primary: Optional[str] = None
            for gene_block in entry.get("genes") or []:
                if isinstance(gene_block, dict):
                    gene_name_block = gene_block.get("geneName")
                    if isinstance(gene_name_block, dict):
                        gene_primary = gene_name_block.get("value")
                        break
            target_tokens = extract_numeric_tokens(gene_primary)
            gene_match = bool(source_tokens and target_tokens and source_tokens & target_tokens)
            species_priority = 0 if species_match else 1
            gene_priority = 0 if gene_match else 1
            candidates.append((species_priority, gene_priority, accession, gene_match, species_name))
            seen.add(acc_upper)
    candidates.sort(key=lambda item: (item[0], item[1], item[2]))
    return [(acc, gene_match, species_name) for _, _, acc, gene_match, species_name in candidates]


def resolve_with_existing_uniprot(enz_entry: dict, seq_ids: Dict[str, str]) -> Optional[UniProtResolution]:
    accession = seq_ids.get("UNIPROT_ID")
    if not accession or accession == NA:
        return None
    additional = ensure_additional_metadata(enz_entry)
    source = additional.get("UNIPROT_ID_SOURCE") or "existing_record"
    additional["UNIPROT_ID_SOURCE"] = source
    return UniProtResolution(accession=accession, provenance=source)


def prepare_structure_directory(structures_dir: str, fasta_id: str) -> str:
    subfolder = os.path.join(structures_dir, fasta_id)
    ensure_dir(subfolder)
    struct_folder = os.path.join(subfolder, "structure_file")
    ensure_dir(struct_folder)
    return struct_folder


def download_structures_for_uniprot(
    accession: str,
    struct_folder: str,
    fasta_id: str,
    failure_log: List[Dict[str, str]],
) -> List[str]:
    structure_files: List[str] = []
    pdb_ids = get_pdb_ids_from_uniprot(accession)
    if pdb_ids:
        preview = ", ".join(pdb_ids[:5])
        if len(pdb_ids) > 5:
            preview += ", ..."
        print(f"[DEBUG]   → {accession} linked to {len(pdb_ids)} experimental PDB IDs: {preview}")
    else:
        print(f"[DEBUG]   → No experimental PDB structures linked to {accession}")
    for pdb_id in pdb_ids:
        pdb_url = f"https://files.rcsb.org/download/{pdb_id}.pdb"
        destination = os.path.join(struct_folder, f"{pdb_id}.pdb")
        try:
            with urlrequest.urlopen(pdb_url, timeout=10) as resp:
                data = resp.read()
            with open(destination, "wb") as fh:
                fh.write(data)
            structure_files.append(destination)
            print(f"[DEBUG]   → Downloaded PDB {pdb_id} for {accession}")
        except urlerror.HTTPError as exc:
            failure_log.append(
                {
                    "fasta_id": fasta_id,
                    "method": "DownloadPDB",
                    "error": f"Could not fetch {pdb_id}.pdb",
                }
            )
            print(f"[DEBUG]   → Failed to download PDB {pdb_id}: {exc}")
        except urlerror.URLError as exc:
            failure_log.append(
                {
                    "fasta_id": fasta_id,
                    "method": "DownloadPDB",
                    "error": f"Network error fetching {pdb_id}.pdb: {exc}",
                }
            )
            print(f"[DEBUG]   → Network error downloading PDB {pdb_id}: {exc}")
    identical_reviewed, identical_others = get_identical_uniprot_ids(accession)
    candidate_accessions = build_prioritized_accessions(accession, identical_reviewed, identical_others)
    if not candidate_accessions:
        candidate_accessions = [accession]
    else:
        preview = ", ".join(candidate_accessions[:5])
        if len(candidate_accessions) > 5:
            preview += ", ..."
        print(f"[DEBUG]   → Structure accession priority list ({len(candidate_accessions)} total): {preview}")
    af_path = None
    for acc in candidate_accessions:
        af_path = download_alphafold_model(acc, struct_folder)
        if af_path:
            if acc != accession:
                print(f"[DEBUG]   → Using AlphaFold model from identical accession {acc}")
            structure_files.append(af_path)
            print(f"[DEBUG]   → AlphaFold structure saved to {os.path.basename(af_path)}")
            break
    if not af_path:
        print(f"[DEBUG]   → No AlphaFold structure found for {accession} or identical accessions.")
        for acc in candidate_accessions:
            swiss_path = download_swissmodel_structure(acc, struct_folder)
            if swiss_path:
                if acc != accession:
                    print(f"[DEBUG]   → Retrieved SWISS-MODEL structure using accession {acc}")
                structure_files.append(swiss_path)
                print(f"[DEBUG]   → SWISS-MODEL structure saved to {os.path.basename(swiss_path)}")
                break
    else:
        print(f"[DEBUG]   → AlphaFold retrieval succeeded for {accession}")
    if not structure_files:
        failure_log.append(
            {
                "fasta_id": fasta_id,
                "method": "StructureUnavailable",
                "error": "No structure found via PDB, AlphaFold, or SWISS-MODEL",
            }
        )
        print(
            f"[DEBUG]   → No structures retrieved for {accession}; "
            "recorded failure for troubleshooting."
        )
    else:
        print(
            f"[DEBUG]   → Retrieved {len(structure_files)} structure file(s) for {accession}: "
            f"{', '.join(os.path.basename(path) for path in structure_files)}"
        )
    return structure_files


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description=(
            "Select BAHD sequences by species from separate characterized and "
            "uncharacterized FASTA files, copy characterized structures, and "
            "fetch structures for novel sequences."
        )
    )
    parser.add_argument(
        "--char_fasta",
        required=True,
        help="Characterized/deduplicated FASTA associated with the final DB build.",
    )
    parser.add_argument(
        "--unchar_fasta",
        required=True,
        help="Uncharacterized BAHD FASTA to resolve for prediction.",
    )
    parser.add_argument("--enzyme_db", required=True, help="Enzyme JSON database (e.g., data/database/BAHDv8.pfam.og.struct.json).")
    parser.add_argument(
        "--species_lineages",
        default="data/orthology/BAHDv8_species_lineages.tsv",
        help="Species lineage TSV with BINOMIAL_NAME and FOUR_LETTER_NAME columns.",
    )
    parser.add_argument(
        "--species",
        action="append",
        default=[],
        help="Optional focus BINOMIAL_NAME list for downstream summaries/figures. Repeat flag for multiple species.",
    )
    parser.add_argument(
        "--species_file",
        help="Optional file with one BINOMIAL_NAME per line for downstream summaries/figures.",
    )
    parser.add_argument(
        "--retrieval_scope",
        choices=("all", "selected"),
        default="all",
        help=(
            "Whether to retrieve structures for all species present in the FASTAs or only "
            "the explicitly selected species list (default: all)."
        ),
    )
    parser.add_argument(
        "--structures_dir",
        required=True,
        help="Root directory containing existing characterized structures (keyed by fasta_id).",
    )
    parser.add_argument(
        "--funcpred_structures_dir",
        required=True,
        help="Output root directory; species folders containing copied and newly fetched structures are written here.",
    )
    parser.add_argument(
        "--fetch_structures_log",
        help="JSON log file capturing run details and redundancy entries. Defaults to <funcpred_structures_dir>/fetch_structures.log.",
    )
    parser.add_argument(
        "--uniprot_map_tsv",
        default=None,
        help="Persistent TSV cache mapping uncharacterized FASTA IDs to discovered UniProt accessions.",
    )
    parser.add_argument(
        "--store_structures",
        action=argparse.BooleanOptionalAction,
        default=True,
        help="Store copied/fetched structures on disk (default: true).",
    )
    parser.add_argument(
        "--retry_terminal_statuses",
        action="store_true",
        help=(
            "Re-attempt sequences already marked in the TSV map with terminal non-structure "
            "statuses such as no_uniprot_found or uniprot_resolved_no_structure."
        ),
    )
    parser.add_argument(
        "--resolution_order",
        choices=("uniprot_first", "genbank_blast_first"),
        default="genbank_blast_first",
        help=(
            "Whether to try direct UniProt search before GenBank BLAST or vice versa "
            "(default: genbank_blast_first)."
        ),
    )
    parser.add_argument(
        "--ncbi_email",
        default=None,
        help="Email for remote NCBI BLAST requests. Required to enable GenBank BLAST resolution.",
    )
    parser.add_argument(
        "--blast_db",
        default="nr",
        help="NCBI protein BLAST database for GenBank accession discovery (default: nr).",
    )
    parser.add_argument(
        "--blast_hitlist_size",
        type=int,
        default=10,
        help="Maximum BLAST hits to inspect per query (default: 10).",
    )
    parser.add_argument(
        "--blast_request_delay",
        type=float,
        default=0.34,
        help="Delay between remote BLAST submissions in seconds (default: 0.34).",
    )
    parser.add_argument(
        "--blast_max_wait_seconds",
        type=float,
        default=90.0,
        help="Maximum wall-clock time to wait for a single remote BLAST query and parse (default: 90).",
    )
    parser.add_argument("-p", "--person", required=True, help="Initials or name for the run log.")
    parser.add_argument(
        "--species_summary_only",
        action="store_true",
        help="Only copy characterized structures and compute redundancy statistics; skip fetching for novel sequences.",
    )
    return parser.parse_args()


def _normalize_species(name: str) -> str:
    return " ".join(name.strip().lower().split())


def load_species_lineages(
    lineages_path: str,
) -> Tuple[Dict[str, str], Set[str]]:
    """Return mapping from four-letter species code to canonical BINOMIAL_NAME and the full species set."""
    code_to_species: Dict[str, str] = {}
    species_names: Set[str] = set()
    with open(lineages_path, "r", encoding="utf-8") as handle:
        reader = csv.DictReader(handle, delimiter="\t")
        for row in reader:
            binomial = (row.get("BINOMIAL_NAME") or "").strip()
            code = (row.get("FOUR_LETTER_NAME") or "").strip()
            if not binomial or not code:
                continue
            species_names.add(binomial)
            if code not in code_to_species:
                code_to_species[code] = binomial
    return code_to_species, species_names


def collect_species_targets(
    species_args: Sequence[str],
    species_file: Optional[str],
    available_species: Iterable[str],
) -> List[str]:
    """Normalize and validate optional focus species names against the lineage table."""
    requested: List[str] = []
    requested.extend(species_args or [])
    if species_file:
        with open(species_file, "r", encoding="utf-8") as handle:
            for line in handle:
                cleaned = line.strip()
                if cleaned:
                    requested.append(cleaned)
    if not requested:
        return []

    normalized_to_canonical: Dict[str, str] = {}
    for canonical in available_species:
        normalized_to_canonical[_normalize_species(canonical)] = canonical

    resolved: List[str] = []
    for item in requested:
        normalized = _normalize_species(item)
        canonical = normalized_to_canonical.get(normalized)
        if not canonical:
            raise ValueError(f"Species '{item}' not found in {len(normalized_to_canonical)} BINOMIAL_NAME entries.")
        resolved.append(canonical)
    return sorted(set(resolved))


def load_species_records_from_fasta(
    fasta_path: str,
    species_prefix_to_binomial: Mapping[str, str],
) -> Dict[str, List[Dict[str, str]]]:
    species_records: Dict[str, List[Dict[str, str]]] = defaultdict(list)
    for rec in SeqIO.parse(fasta_path, "fasta"):
        fasta_id = rec.id
        prefix = fasta_id.split("_", 1)[0]
        species = species_prefix_to_binomial.get(prefix)
        if not species:
            continue
        species_records[species].append({"id": fasta_id, "sequence": str(rec.seq)})
    return species_records


def extract_species_from_hit(hit_def: str) -> str:
    if not hit_def:
        return ""
    match = re.search(r"\[(.+?)\]$", hit_def)
    if match:
        return match.group(1).strip()
    return ""


def species_matches(reference_species: str, candidate_species: str) -> bool:
    """Return True when the candidate contains the reference genus+species, allowing subspecies/strain suffixes."""
    if not reference_species or reference_species.upper() == NA or not candidate_species:
        return False
    reference_parts = reference_species.split()
    if len(reference_parts) < 2:
        return reference_species.lower() in candidate_species.lower()
    genus_token = reference_parts[0].lower()
    species_token = reference_parts[1].lower()
    candidate_lower = candidate_species.lower()
    return genus_token in candidate_lower and species_token in candidate_lower


def blast_identical_genbank_accession(
    *,
    fasta_id: str,
    sequence: str,
    species: str,
    email: Optional[str],
    blast_db: str,
    hitlist_size: int,
    request_delay: float,
    max_wait_seconds: float,
    last_request_time: Optional[float],
) -> Tuple[Optional[Dict[str, str]], Optional[float]]:
    if not email:
        return None, last_request_time
    cleaned_sequence = re.sub(r"\s+", "", sequence or "")
    if not cleaned_sequence:
        return None, last_request_time

    def _run_qblast():
        handle = NCBIWWW.qblast(
            "blastp",
            blast_db,
            cleaned_sequence,
            hitlist_size=hitlist_size,
            format_type="XML",
            expect=0.001,
        )
        try:
            return NCBIXML.read(handle)
        finally:
            try:
                handle.close()
            except Exception:
                pass

    try:
        if request_delay and last_request_time is not None:
            elapsed = time.monotonic() - last_request_time
            if elapsed < request_delay:
                time.sleep(request_delay - elapsed)
        print(f"[BLAST] Running BLASTP for {fasta_id} ({species})...")
        with concurrent.futures.ThreadPoolExecutor(max_workers=1) as executor:
            future = executor.submit(_run_qblast)
            blast_record = future.result(timeout=max_wait_seconds)
        last_request_time = time.monotonic()
    except concurrent.futures.TimeoutError:
        print(f"[BLAST] Timed out for {fasta_id} after {max_wait_seconds:.1f} seconds")
        return {
            "blast_status": "timeout",
            "genbank_prot": "",
            "blast_hit_species": "",
            "blast_identity": "",
            "blast_align_length": "",
            "blast_query_length": str(len(cleaned_sequence)),
            "blast_gaps": "",
            "blast_evalue": "",
            "blast_bitscore": "",
        }, last_request_time
    except Exception as exc:
        print(f"[BLAST] Failed for {fasta_id}: {exc}")
        return {
            "blast_status": "error",
            "genbank_prot": "",
            "blast_hit_species": "",
            "blast_identity": "",
            "blast_align_length": "",
            "blast_query_length": str(len(cleaned_sequence)),
            "blast_gaps": "",
            "blast_evalue": "",
            "blast_bitscore": "",
        }, last_request_time

    for alignment in blast_record.alignments:
        hit_species = extract_species_from_hit(getattr(alignment, "hit_def", ""))
        if not species_matches(species, hit_species):
            continue
        for hsp in alignment.hsps:
            identities = int(getattr(hsp, "identities", 0) or 0)
            align_len = int(getattr(hsp, "align_length", 0) or 0)
            gaps = int(getattr(hsp, "gaps", 0) or 0)
            if identities == len(cleaned_sequence) and align_len == len(cleaned_sequence) and gaps == 0:
                return {
                    "blast_status": "accepted_identical_species_match",
                    "genbank_prot": getattr(alignment, "accession", "") or "",
                    "blast_hit_species": hit_species,
                    "blast_identity": str(identities),
                    "blast_align_length": str(align_len),
                    "blast_query_length": str(len(cleaned_sequence)),
                    "blast_gaps": str(gaps),
                    "blast_evalue": str(getattr(hsp, "expect", "") or ""),
                    "blast_bitscore": str(getattr(hsp, "bits", "") or ""),
                }, last_request_time

    return {
        "blast_status": "no_identical_species_match",
        "genbank_prot": "",
        "blast_hit_species": "",
        "blast_identity": "",
        "blast_align_length": "",
        "blast_query_length": str(len(cleaned_sequence)),
        "blast_gaps": "",
        "blast_evalue": "",
        "blast_bitscore": "",
    }, last_request_time


UNIPROT_MAP_COLUMNS = [
    "fasta_id",
    "species",
    "sequence_sha256",
    "blast_status",
    "genbank_prot",
    "blast_hit_species",
    "blast_identity",
    "blast_align_length",
    "blast_query_length",
    "blast_gaps",
    "blast_evalue",
    "blast_bitscore",
    "cached_uniprot_id",
    "provenance",
    "gene_match",
    "species_match",
    "status",
    "last_updated",
]


def sequence_sha256(sequence: str) -> str:
    return hashlib.sha256(_normalize_sequence(sequence).encode("utf-8")).hexdigest()


def load_uniprot_map(path: str) -> Dict[str, Dict[str, str]]:
    if not os.path.isfile(path):
        return {}
    with open(path, "r", encoding="utf-8") as handle:
        reader = csv.DictReader(handle, delimiter="\t")
        out: Dict[str, Dict[str, str]] = {}
        for row in reader:
            fasta_id = (row.get("fasta_id") or "").strip()
            if fasta_id:
                out[fasta_id] = {key: str(value or "") for key, value in row.items()}
        return out


def write_uniprot_map(path: str, mapping: Mapping[str, Mapping[str, str]]) -> None:
    os.makedirs(os.path.dirname(path) or ".", exist_ok=True)
    with open(path, "w", encoding="utf-8", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=UNIPROT_MAP_COLUMNS, delimiter="\t")
        writer.writeheader()
        for fasta_id in sorted(mapping):
            row = dict(mapping[fasta_id])
            writer.writerow({column: str(row.get(column, "")) for column in UNIPROT_MAP_COLUMNS})


def upsert_uniprot_map_row(
    mapping: Dict[str, Dict[str, str]],
    *,
    fasta_id: str,
    species: str,
    sequence: str,
    blast_status: Optional[str] = None,
    genbank_prot: Optional[str] = None,
    blast_hit_species: Optional[str] = None,
    blast_identity: Optional[str] = None,
    blast_align_length: Optional[str] = None,
    blast_query_length: Optional[str] = None,
    blast_gaps: Optional[str] = None,
    blast_evalue: Optional[str] = None,
    blast_bitscore: Optional[str] = None,
    accession: Optional[str] = None,
    provenance: Optional[str] = None,
    gene_match: Optional[bool] = None,
    species_match: Optional[bool] = None,
    status: str = "",
) -> None:
    prior = mapping.get(fasta_id, {})
    mapping[fasta_id] = {
        "fasta_id": fasta_id,
        "species": species,
        "sequence_sha256": sequence_sha256(sequence),
        "blast_status": blast_status if blast_status is not None else str(prior.get("blast_status", "")),
        "genbank_prot": genbank_prot if genbank_prot is not None else str(prior.get("genbank_prot", "")),
        "blast_hit_species": blast_hit_species if blast_hit_species is not None else str(prior.get("blast_hit_species", "")),
        "blast_identity": blast_identity if blast_identity is not None else str(prior.get("blast_identity", "")),
        "blast_align_length": blast_align_length if blast_align_length is not None else str(prior.get("blast_align_length", "")),
        "blast_query_length": blast_query_length if blast_query_length is not None else str(prior.get("blast_query_length", "")),
        "blast_gaps": blast_gaps if blast_gaps is not None else str(prior.get("blast_gaps", "")),
        "blast_evalue": blast_evalue if blast_evalue is not None else str(prior.get("blast_evalue", "")),
        "blast_bitscore": blast_bitscore if blast_bitscore is not None else str(prior.get("blast_bitscore", "")),
        "cached_uniprot_id": accession or "",
        "provenance": provenance or "",
        "gene_match": "true" if gene_match else "false" if gene_match is not None else "",
        "species_match": "true" if species_match else "false" if species_match is not None else "",
        "status": status,
        "last_updated": datetime.utcnow().isoformat(),
    }


def get_cached_uniprot_row(
    mapping: Mapping[str, Mapping[str, str]],
    *,
    fasta_id: str,
    sequence: str,
) -> Optional[Mapping[str, str]]:
    row = mapping.get(fasta_id)
    if not row:
        return None
    if row.get("sequence_sha256") != sequence_sha256(sequence):
        return None
    return row


TERMINAL_NON_STRUCTURE_STATUSES = {
    "no_uniprot_found",
    "resolved_uniprot_only",
    "uniprot_resolved_no_structure",
}



def copy_existing_structures(source_root: str, species_root: str, fasta_id: str) -> bool:
    """Copy <source_root>/<fasta_id>/structure_file → <species_root>/<fasta_id>/structure_file."""
    src_struct = os.path.join(source_root, fasta_id, "structure_file")
    if not os.path.isdir(src_struct):
        return False
    dest_struct = os.path.join(species_root, fasta_id, "structure_file")
    os.makedirs(dest_struct, exist_ok=True)
    # Idempotent: if destination already has structure files, keep them.
    if any(os.path.isfile(os.path.join(dest_struct, f)) for f in os.listdir(dest_struct)):
        return True
    copied = False
    for name in os.listdir(src_struct):
        src_path = os.path.join(src_struct, name)
        dest_path = os.path.join(dest_struct, name)
        if os.path.isfile(src_path):
            shutil.copy2(src_path, dest_path)
            copied = True
    return copied


def record_redundancy(
    store: List[Dict[str, str]],
    species: str,
    sequence_id: str,
    status: str,
    references: Optional[Iterable[str]] = None,
    notes: Optional[str] = None,
) -> None:
    store.append(
        {
            "species": species,
            "sequence_id": sequence_id,
            "status": status,
            "reference_ids": ",".join(references) if references else "",
            "notes": notes or "",
        }
    )


def structures_already_present(root_dir: str, fasta_id: str) -> bool:
    """Return True if structure_file folder exists and contains at least one file."""
    struct_dir = os.path.join(root_dir, fasta_id, "structure_file")
    if not os.path.isdir(struct_dir):
        return False
    for name in os.listdir(struct_dir):
        if os.path.isfile(os.path.join(struct_dir, name)):
            return True
    return False


def extract_numeric_tokens(text: Optional[str]) -> Set[str]:
    if not text:
        return set()
    tokens: Set[str] = set()
    current = ""
    for ch in text:
        if ch.isdigit():
            current += ch
        else:
            if current:
                tokens.add(current)
                current = ""
    if current:
        tokens.add(current)
    return tokens


def collect_candidate_accessions(
    entry: dict,
    sequence: str,
    target_species: Optional[str],
) -> List[Tuple[str, str]]:
    gene_id = extract_gene_id(entry.get("fasta_id"))
    target_token = extract_species_token(target_species) if target_species else None
    annotated: List[Tuple[str, str, bool, Optional[str], bool]] = []
    seen: Set[str] = set()

    def add_candidate(
        acc: str,
        provenance: str,
        matches_species: bool,
        species_name: Optional[str],
        gene_match: bool,
    ) -> None:
        acc_upper = acc.upper()
        if acc_upper in seen:
            return
        seen.add(acc_upper)
        annotated.append((acc, provenance, matches_species, species_name, gene_match))

    kb_matches = find_uniprotkb_by_gene(gene_id, sequence, target_species)
    if kb_matches:
        print(
            f"[UniProtKB] → {len(kb_matches)} accession(s) matched by gene name for '{gene_id}'."
        )
    for accession, gene_match, species_name in kb_matches:
        is_match = species_name_matches(target_token, species_name)
        if species_name:
            match_note = " (species match)" if is_match else ""
            gene_note = " (gene match)" if gene_match else ""
            print(f"[UniProtKB]     - {accession} from {species_name}{match_note}{gene_note}")
        add_candidate(accession, "uniprotkb_gene_search", is_match, species_name, gene_match)

    direct_matches = find_uniprot_matches(gene_id, sequence)
    if direct_matches:
        print(
            f"[UniParc]   → {len(direct_matches)} UniProtKB accessions retained after "
            f"sequence matching for '{gene_id}'."
        )
    for accession in direct_matches:
        species_name, is_match = evaluate_species_priority(accession, target_token)
        if species_name:
            match_note = " (species match)" if is_match else ""
            print(f"[UniParc]       - {accession} from {species_name}{match_note}")
        add_candidate(accession, "uniparc_search", is_match, species_name, False)

    if not annotated:
        print(f"[DEBUG]   → No UniProtKB candidates identified for '{gene_id}'.")
        return []

    def _sort_key(item: Tuple[str, str, bool, Optional[str], bool]) -> Tuple[int, int, int, str]:
        accession, _, is_match, species_name, gene_match = item
        match_priority = 0 if is_match else 1
        gene_priority = 0 if gene_match else 1
        species_len = len(species_name) if species_name else 10**6
        return (match_priority, gene_priority, len(accession), species_len, accession)

    match_count = sum(1 for _, _, match, _, _ in annotated if match)
    ordered = sorted(annotated, key=_sort_key)

    print(
        f"[DEBUG]   → Candidate accession list prepared with {len(ordered)} entries "
        f"({match_count} species matches prioritized)."
    )
    prioritized: List[Tuple[str, str, bool, bool]] = []
    for accession, provenance, species_match, _, gene_match in ordered:
        prioritized.append((accession, provenance, gene_match, species_match))
    return prioritized


def try_cached_or_genbank_resolution(
    *,
    rec: Mapping[str, str],
    species: str,
    cached_row: Optional[Mapping[str, str]],
    uniprot_map: Dict[str, Dict[str, str]],
    uniprot_map_tsv: str,
) -> List[Tuple[str, str, bool, bool]]:
    candidate_accessions: List[Tuple[str, str, bool, bool]] = []
    if cached_row is None:
        return candidate_accessions
    cached_acc = (cached_row.get("cached_uniprot_id") or "").strip()
    cached_genbank = (cached_row.get("genbank_prot") or "").strip()
    if cached_acc:
        return [
            (
                cached_acc,
                (cached_row.get("provenance") or "cached_uniprot_map"),
                (cached_row.get("gene_match") or "").strip().lower() == "true",
                (cached_row.get("species_match") or "").strip().lower() == "true",
            )
        ]
    if cached_genbank and (cached_row.get("blast_status") or "").startswith("accepted_"):
        resolved = resolve_uniprot_from_genbank(cached_genbank, rec["sequence"])
        if resolved:
            upsert_uniprot_map_row(
                uniprot_map,
                fasta_id=rec["id"],
                species=species,
                sequence=rec["sequence"],
                accession=resolved,
                provenance="genbank_blast_lookup",
                gene_match=False,
                species_match=True,
                status="uniprot_resolved_from_genbank",
            )
            write_uniprot_map(uniprot_map_tsv, uniprot_map)
            return [(resolved, "genbank_blast_lookup", False, True)]
    return candidate_accessions


def main() -> None:
    args = parse_args()
    if str(args.blast_db).strip().lower() in {"nt", "nucleotide", "nuccore"}:
        raise SystemExit("--blast_db must be a protein database when using BLASTP (for example: nr).")
    os.makedirs(args.funcpred_structures_dir, exist_ok=True)
    fetch_structures_log = (
        args.fetch_structures_log
        if args.fetch_structures_log
        else os.path.join(args.funcpred_structures_dir, "fetch_structures.log")
    )
    uniprot_map_tsv = (
        args.uniprot_map_tsv
        if args.uniprot_map_tsv
        else os.path.join(args.funcpred_structures_dir, "unchar_BAHD_uniprot_map.tsv")
    )
    uniprot_map = load_uniprot_map(uniprot_map_tsv)

    code_to_species, available_species = load_species_lineages(args.species_lineages)
    focus_species = collect_species_targets(args.species, args.species_file, available_species)
    species_prefix_to_binomial = dict(code_to_species)

    species_char_records = load_species_records_from_fasta(
        args.char_fasta,
        species_prefix_to_binomial,
    )
    species_unchar_records = load_species_records_from_fasta(
        args.unchar_fasta,
        species_prefix_to_binomial,
    )

    redundancy_entries: List[Dict[str, str]] = []
    failed_downloads: List[Dict[str, str]] = []
    run_records: List[Dict[str, object]] = []
    cached_map_hits = 0
    all_species = sorted(set(species_char_records) | set(species_unchar_records))
    if args.retrieval_scope == "selected":
        if not focus_species:
            raise SystemExit(
                "--retrieval_scope selected requires --species and/or --species_file."
            )
        process_species = [species for species in all_species if species in set(focus_species)]
    else:
        process_species = all_species
    blast_last_request_time: Optional[float] = None

    for species in process_species:
        characterized = list(species_char_records.get(species, []))
        uncharacterized = list(species_unchar_records.get(species, []))
        records = characterized + uncharacterized
        species_dir = os.path.join(args.funcpred_structures_dir, species.replace(" ", "_"))
        os.makedirs(species_dir, exist_ok=True)

        char_seq_map: Dict[str, List[str]] = defaultdict(list)
        for rec in characterized:
            char_seq_map[rec["sequence"]].append(rec["id"])

        char_copy_success = 0
        char_copy_failures = 0
        if args.store_structures:
            for rec in characterized:
                if structures_already_present(species_dir, rec["id"]):
                    char_copy_success += 1
                    continue
                copied = copy_existing_structures(args.structures_dir, species_dir, rec["id"])
                if copied:
                    char_copy_success += 1
                else:
                    char_copy_failures += 1
                    failed_downloads.append(
                        {
                            "fasta_id": rec["id"],
                            "method": "CopyExistingStructure",
                            "error": f"Missing structure files under {args.structures_dir}",
                        }
                    )

        redundant_to_char = 0
        duplicate_novel = 0
        novel_unique: List[Dict[str, str]] = []
        seen_sequences: Dict[str, str] = {}

        for rec in uncharacterized:
            seq = rec["sequence"]
            matches = char_seq_map.get(seq)
            if matches:
                redundant_to_char += 1
                record_redundancy(
                    redundancy_entries,
                    species,
                    rec["id"],
                    "matches_characterized_sequence",
                    references=matches,
                )
                for char_id in matches:
                    record_redundancy(
                        redundancy_entries,
                        species,
                        char_id,
                        "characterized_matched_by_uncharacterized",
                        references=[rec["id"]],
                        notes="reciprocal logging of redundancy",
                    )
                continue
            prior = seen_sequences.get(seq)
            if prior:
                duplicate_novel += 1
                record_redundancy(
                    redundancy_entries,
                    species,
                    rec["id"],
                    "duplicate_uncharacterized_sequence",
                    references=[prior],
                )
                continue
            seen_sequences[seq] = rec["id"]
            novel_unique.append(rec)

        novel_download_success = 0
        novel_resolved_no_struct = 0
        novel_no_uniprot = 0
        novel_cached_hits = 0
        novel_genbank_blast_hits = 0
        novel_genbank_blast_failures = 0
        novel_terminal_status_skips = 0

        if not args.species_summary_only and novel_unique:
            for rec in novel_unique:
                if args.store_structures and structures_already_present(species_dir, rec["id"]):
                    novel_download_success += 1
                    upsert_uniprot_map_row(
                        uniprot_map,
                        fasta_id=rec["id"],
                        species=species,
                        sequence=rec["sequence"],
                        accession=None,
                        provenance=None,
                        gene_match=None,
                        species_match=None,
                        status="existing_structure_on_disk",
                    )
                    continue
                seq_ids = {
                    "UNIPROT_ID": NA,
                    "GENBANK_PROT": NA,
                }
                entry = {
                    "fasta_id": rec["id"],
                    "sequence_ids": seq_ids,
                    "additional_metadata": {"species": species},
                }
                struct_folder = prepare_structure_directory(species_dir, rec["id"]) if args.store_structures else ""
                cached_row = get_cached_uniprot_row(
                    uniprot_map,
                    fasta_id=rec["id"],
                    sequence=rec["sequence"],
                )
                if cached_row is not None and not args.retry_terminal_statuses:
                    cached_status = (cached_row.get("status") or "").strip()
                    if cached_status in TERMINAL_NON_STRUCTURE_STATUSES:
                        novel_terminal_status_skips += 1
                        if cached_status == "no_uniprot_found":
                            novel_no_uniprot += 1
                        else:
                            novel_resolved_no_struct += 1
                        continue
                candidate_accessions: List[Tuple[str, str, bool, bool]] = []
                if cached_row is not None:
                    cached_map_hits += 1
                    novel_cached_hits += 1
                    candidate_accessions = try_cached_or_genbank_resolution(
                        rec=rec,
                        species=species,
                        cached_row=cached_row,
                        uniprot_map=uniprot_map,
                        uniprot_map_tsv=uniprot_map_tsv,
                    )
                    if not candidate_accessions and (cached_row.get("status") or "") == "no_uniprot_found":
                        novel_no_uniprot += 1
                        continue

                if not candidate_accessions and args.resolution_order == "uniprot_first":
                    candidate_accessions = collect_candidate_accessions(
                        entry,
                        rec["sequence"],
                        target_species=species,
                    )

                if not candidate_accessions:
                    blast_result, blast_last_request_time = blast_identical_genbank_accession(
                        fasta_id=rec["id"],
                        sequence=rec["sequence"],
                        species=species,
                        email=args.ncbi_email,
                        blast_db=args.blast_db,
                        hitlist_size=args.blast_hitlist_size,
                        request_delay=args.blast_request_delay,
                        max_wait_seconds=args.blast_max_wait_seconds,
                        last_request_time=blast_last_request_time,
                    )
                    if blast_result is not None:
                        blast_uniprot = None
                        gb_acc = (blast_result.get("genbank_prot") or "").strip()
                        if gb_acc and (blast_result.get("blast_status") or "").startswith("accepted_"):
                            novel_genbank_blast_hits += 1
                            blast_uniprot = resolve_uniprot_from_genbank(gb_acc, rec["sequence"])
                            if blast_uniprot:
                                candidate_accessions = [
                                    (blast_uniprot, "genbank_blast_lookup", False, True)
                                ]
                        elif (blast_result.get("blast_status") or "") not in {"", "accepted_identical_species_match"}:
                            novel_genbank_blast_failures += 1
                        upsert_uniprot_map_row(
                            uniprot_map,
                            fasta_id=rec["id"],
                            species=species,
                            sequence=rec["sequence"],
                            blast_status=blast_result.get("blast_status"),
                            genbank_prot=blast_result.get("genbank_prot"),
                            blast_hit_species=blast_result.get("blast_hit_species"),
                            blast_identity=blast_result.get("blast_identity"),
                            blast_align_length=blast_result.get("blast_align_length"),
                            blast_query_length=blast_result.get("blast_query_length"),
                            blast_gaps=blast_result.get("blast_gaps"),
                            blast_evalue=blast_result.get("blast_evalue"),
                            blast_bitscore=blast_result.get("blast_bitscore"),
                            accession=blast_uniprot,
                            provenance="genbank_blast_lookup" if blast_uniprot else None,
                            gene_match=False if blast_uniprot else None,
                            species_match=True if blast_uniprot else None,
                            status="uniprot_resolved_from_genbank" if blast_uniprot else "genbank_blast_complete",
                        )
                        write_uniprot_map(uniprot_map_tsv, uniprot_map)

                if not candidate_accessions and args.resolution_order == "genbank_blast_first":
                    candidate_accessions = collect_candidate_accessions(
                        entry,
                        rec["sequence"],
                        target_species=species,
                    )
                success = False
                if candidate_accessions:
                    best_accession, best_provenance, best_gene_match, best_species_match = candidate_accessions[0]
                    if not args.store_structures:
                        upsert_uniprot_map_row(
                            uniprot_map,
                            fasta_id=rec["id"],
                            species=species,
                            sequence=rec["sequence"],
                            accession=best_accession,
                            provenance=best_provenance,
                            gene_match=best_gene_match,
                            species_match=best_species_match,
                            status="resolved_uniprot_only",
                        )
                        write_uniprot_map(uniprot_map_tsv, uniprot_map)
                        novel_resolved_no_struct += 1
                        continue
                    print(
                        f"[DEBUG] [{rec['id']}] Evaluating {len(candidate_accessions)} candidate UniProt "
                        "accessions for structure retrieval."
                    )
                    for accession, provenance, gene_match, species_match in candidate_accessions:
                        print(
                            f"[DEBUG] [{rec['id']}] Attempting structure download via {accession} "
                            f"(source: {provenance})."
                        )
                        files = download_structures_for_uniprot(
                            accession,
                            struct_folder,
                            rec["id"],
                            failed_downloads,
                        )
                        if files:
                            record_uniprot_resolution(
                                entry,
                                seq_ids,
                                accession,
                                provenance,
                                gene_match=gene_match,
                                species_match=species_match,
                            )
                            novel_download_success += 1
                            print(
                                f"[DEBUG] [{rec['id']}] Structure retrieval succeeded using {accession} "
                                f"({len(files)} file(s))."
                            )
                            upsert_uniprot_map_row(
                                uniprot_map,
                                fasta_id=rec["id"],
                                species=species,
                                sequence=rec["sequence"],
                                accession=accession,
                                provenance=provenance,
                                gene_match=gene_match,
                                species_match=species_match,
                                status="structure_retrieved",
                            )
                            write_uniprot_map(uniprot_map_tsv, uniprot_map)
                            success = True
                            break
                    if not success:
                        novel_resolved_no_struct += 1
                        upsert_uniprot_map_row(
                            uniprot_map,
                            fasta_id=rec["id"],
                            species=species,
                            sequence=rec["sequence"],
                            accession=best_accession,
                            provenance=best_provenance,
                            gene_match=best_gene_match,
                            species_match=best_species_match,
                            status="uniprot_resolved_no_structure",
                        )
                        write_uniprot_map(uniprot_map_tsv, uniprot_map)
                        print(
                            f"[DEBUG] [{rec['id']}] Candidate UniProt accessions evaluated but no "
                            "structures were retrieved."
                        )
                else:
                    novel_no_uniprot += 1
                    upsert_uniprot_map_row(
                        uniprot_map,
                        fasta_id=rec["id"],
                        species=species,
                        sequence=rec["sequence"],
                        accession=None,
                        provenance=None,
                        gene_match=None,
                        species_match=None,
                        status="no_uniprot_found",
                    )
                    write_uniprot_map(uniprot_map_tsv, uniprot_map)
                    failed_downloads.append(
                        {
                            "fasta_id": rec["id"],
                            "method": "No_confirmed_UniProt",
                            "error": "No matching UniProt ID found",
                        }
                    )
                    print(
                        f"[DEBUG] [{rec['id']}] Unable to locate UniProt accessions matching the sequence."
                    )

        run_records.append(
            {
                "species": species,
                "total_sequences": len(records),
                "characterized_sequences": len(characterized),
                "uncharacterized_sequences": len(uncharacterized),
                "novel_unique_sequences": len(novel_unique),
                "novel_matches_characterized": redundant_to_char,
                "novel_duplicate_sequences": duplicate_novel,
                "structures_copied": char_copy_success,
                "structure_copy_failures": char_copy_failures,
                "novel_structures_downloaded": novel_download_success,
                "novel_resolved_without_structure": novel_resolved_no_struct,
                "novel_uniprot_unresolved": novel_no_uniprot,
                "novel_uniprot_cache_hits": novel_cached_hits,
                "novel_genbank_blast_hits": novel_genbank_blast_hits,
                "novel_genbank_blast_failures": novel_genbank_blast_failures,
                "novel_terminal_status_skips": novel_terminal_status_skips,
            }
        )
        write_uniprot_map(uniprot_map_tsv, uniprot_map)

    write_uniprot_map(uniprot_map_tsv, uniprot_map)

    log_entry = {
        "time": datetime.utcnow().isoformat(),
        "person": args.person,
        "args": {
            "char_fasta": args.char_fasta,
            "unchar_fasta": args.unchar_fasta,
            "enzyme_db": args.enzyme_db,
            "species_lineages": args.species_lineages,
            "focus_species": focus_species,
            "retrieval_scope": args.retrieval_scope,
            "processed_species": process_species,
            "structures_dir": args.structures_dir,
            "funcpred_structures_dir": args.funcpred_structures_dir,
            "species_summary_only": args.species_summary_only,
            "store_structures": bool(args.store_structures),
            "retry_terminal_statuses": bool(args.retry_terminal_statuses),
            "resolution_order": args.resolution_order,
            "ncbi_email": args.ncbi_email,
            "blast_db": args.blast_db,
            "blast_hitlist_size": args.blast_hitlist_size,
            "blast_request_delay": args.blast_request_delay,
            "blast_max_wait_seconds": args.blast_max_wait_seconds,
            "uniprot_map_tsv": uniprot_map_tsv,
        },
        "results": run_records,
        "failed_downloads": failed_downloads,
        "redundancy": redundancy_entries,
        "uniprot_map_cache_hits": cached_map_hits,
    }
    append_prediction_log(
        fetch_structures_log,
        "predict_step1_fetch_structures",
        log_entry,
    )
    print(
        f"[INFO] Processed {len(process_species)} species. "
        f"Details logged to {fetch_structures_log}; UniProt map written to {uniprot_map_tsv}."
    )


if __name__ == "__main__":
    main()
