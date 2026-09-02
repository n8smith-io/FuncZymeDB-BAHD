#!/usr/bin/env python3
"""
build_structure_database.py

Script for downloading structure files (PDB or AlphaFold) for each enzyme
in a given JSON database that has a `fasta_id`.  It creates a `structures/`
directory, then a subfolder per `fasta_id`, and writes downloaded .pdb files
inside.  Finally, it annotates each enzyme entry with a new "structure_files"
list and writes out a separate JSON.

TODO: once all structures are folded locally with ESMFold2, the retrieval half
of this script (UniProt ID mapping, UniParc traversal, UniProt BLAST, PDB
cross-reference lookup, AlphaFold DB download -- roughly 700 of these lines)
becomes dead code and should be deleted rather than maintained. Only the
`structure_files` annotation is still needed, and `place_structures_in_directory.py`
already does that for locally predicted structures. See the TODO in
`code/structure/methods.md`.

Usage example:
    python code/structure/build_structure_database.py \
      --enz_db data/database/BAHDv8.pfam.og.json \
      --output_enz_db data/database/BAHDv8.pfam.og.struct.json \
      --fasta_file data/database/BAHDv8.pfam.fa \
      --structures_dir data/structure/BAHDv8_struct \
      --person NS
"""

import os
import json
import argparse
from datetime import datetime
from io import StringIO
import gzip
from Bio import SeqIO
from Bio.Blast import NCBIXML
from urllib import request as urlrequest, error as urlerror

from typing import Dict, List, Optional, Set, Tuple
from dataclasses import dataclass

# Additional imports for ID mapping
import re
import time
import requests
from requests.adapters import HTTPAdapter, Retry

NA = "NA"

API_URL = "https://rest.uniprot.org"


@dataclass
class UniProtResolution:
    accession: str
    provenance: str

def load_enzyme_db(path):
    """Load enzyme JSON database from disk."""
    with open(path, 'r') as f:
        return json.load(f)

def ensure_dir(path):
    """Create directory if it does not exist."""
    if not os.path.isdir(path):
        os.makedirs(path, exist_ok=True)


# Helper: Get PDB IDs from UniProt accession
def get_pdb_ids_from_uniprot(up_acc):
    """
    Returns a list of PDB IDs for a given UniProt accession using fields=xref_pdb.
    """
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

def _normalize_sequence(seq: str) -> str:
    """Return uppercase sequence with whitespace removed."""
    return "".join(seq.split()).upper()



GENBANK_SEQUENCE_SEARCH_CACHE: Dict[Tuple[str, str], Optional[str]] = {}
JSON_HEADERS = {"accept": "application/json"}


def _verify_accessions_by_sequence(
    accessions: List[str],
    normalized_seq: str,
    gb_acc: str,
    checked: Set[str],
) -> Optional[str]:
    for acc in accessions:
        acc_upper = acc.upper()
        if acc_upper in checked:
            continue
        checked.add(acc_upper)
        fasta_url = f"{API_URL}/uniprotkb/{acc}.fasta"
        try:
            fasta_resp = session.get(fasta_url, timeout=15)
        except requests.RequestException as exc:
            print(f"[DEBUG] Failed to retrieve FASTA for {acc}: {exc}")
            continue
        if fasta_resp.status_code == 404:
            continue
        try:
            check_response(fasta_resp)
        except Exception:
            continue
        text_payload = fasta_resp.text
        if not text_payload.strip():
            continue
        try:
            for record in SeqIO.parse(StringIO(text_payload), "fasta"):
                record_seq = _normalize_sequence(str(record.seq))
                if record_seq == normalized_seq:
                    print(f"[DEBUG] Found UniProt accession {acc} via GenBank {gb_acc}")
                    return acc
        except Exception as exc:
            print(f"[DEBUG] Failed parsing FASTA for {acc}: {exc}")
            continue
    return None


def _search_uniprot_accessions_by_genbank(gb_acc: str) -> List[str]:
    params = {
        "query": gb_acc,
        "fields": "accession",
        "sort": "accession desc",
        "size": "10",
    }
    try:
        response = session.get(
            f"{API_URL}/uniprotkb/search",
            headers=JSON_HEADERS,
            params=params,
            timeout=20,
        )
    except requests.RequestException as exc:
        print(f"[DEBUG] UniProt lookup for GenBank {gb_acc} failed: {exc}")
        return []
    if response.status_code in (400, 422):
        try:
            payload = response.json()
        except ValueError:
            payload = {}
        message = payload.get("messages") if isinstance(payload, dict) else None
        if message:
            print(f"[DEBUG] UniProt query '{gb_acc}' rejected: {message}")
        return []
    if response.status_code == 404:
        return []
    try:
        check_response(response)
    except Exception:
        return []
    try:
        payload = response.json()
    except ValueError:
        return []
    results = payload.get("results") if isinstance(payload, dict) else None
    if not results:
        return []
    accessions: List[str] = []
    seen: Set[str] = set()
    for entry in results:
        if not isinstance(entry, dict):
            continue
        primary = entry.get("primaryAccession") or entry.get("accession")
        if not primary:
            continue
        primary_upper = primary.upper()
        if primary_upper in seen:
            continue
        seen.add(primary_upper)
        accessions.append(primary)
    return accessions


def _search_uniparc_ids(gb_acc: str) -> List[str]:
    params = {
        "query": gb_acc,
        "fields": "upi",
        "size": "20",
        "sort": "upi asc",
    }
    try:
        response = session.get(
            f"{API_URL}/uniparc/search",
            headers=JSON_HEADERS,
            params=params,
            timeout=20,
        )
    except requests.RequestException as exc:
        print(f"[DEBUG] UniParc lookup for GenBank {gb_acc} failed: {exc}")
        return []
    if response.status_code == 404:
        return []
    try:
        check_response(response)
    except Exception:
        return []
    try:
        payload = response.json()
    except ValueError:
        return []
    results = payload.get("results") if isinstance(payload, dict) else None
    if not results:
        return []
    uniparc_ids: List[str] = []
    for entry in results:
        if not isinstance(entry, dict):
            continue
        upi = entry.get("uniParcId") or entry.get("upi")
        if upi:
            uniparc_ids.append(upi)
    return uniparc_ids


def _collect_uniprot_accessions_from_uniparc(uni_parc_id: str, normalized_seq: str) -> List[str]:
    try:
        response = session.get(
            f"{API_URL}/uniparc/{uni_parc_id}.json",
            headers=JSON_HEADERS,
            timeout=20,
        )
    except requests.RequestException as exc:
        print(f"[DEBUG] UniParc detail fetch failed for {uni_parc_id}: {exc}")
        return []
    if response.status_code == 404:
        return []
    try:
        check_response(response)
    except Exception:
        return []
    try:
        data = response.json()
    except ValueError:
        return []
    seq_block = data.get("sequence") if isinstance(data, dict) else None
    if isinstance(seq_block, dict):
        value = seq_block.get("value") or seq_block.get("sequence")
        if value and _normalize_sequence(value) != normalized_seq:
            return []
    cross_refs = data.get("uniParcCrossReferences") if isinstance(data, dict) else None
    if not cross_refs:
        return []
    candidates: List[Tuple[int, str]] = []
    seen: Set[str] = set()
    for xref in cross_refs:
        if not isinstance(xref, dict):
            continue
        database = xref.get("database", "") or ""
        if not database.startswith("UniProtKB/"):
            continue
        acc = xref.get("id")
        if not acc:
            continue
        acc_upper = acc.upper()
        if acc_upper in seen:
            continue
        seen.add(acc_upper)
        is_reviewed = "Swiss-Prot" in database
        is_active = bool(xref.get("active", False))
        if is_reviewed and is_active:
            priority = 0
        elif is_reviewed:
            priority = 1
        elif is_active:
            priority = 2
        else:
            priority = 3
        candidates.append((priority, acc))
    candidates.sort(key=lambda item: item[0])
    return [acc for _, acc in candidates]


def find_uniprot_by_genbank(gb_acc: str, seq: Optional[str]) -> Optional[str]:
    """Return UniProt accession when GenBank cross-reference matches sequence."""
    if not gb_acc or not seq or gb_acc == NA:
        return None
    normalized_seq = _normalize_sequence(seq)
    if not normalized_seq:
        return None
    cache_key = (gb_acc.upper(), normalized_seq)
    cached = GENBANK_SEQUENCE_SEARCH_CACHE.get(cache_key)
    if cached is not None:
        return cached

    checked_accessions: Set[str] = set()
    accessions = _search_uniprot_accessions_by_genbank(gb_acc)
    match_acc = _verify_accessions_by_sequence(accessions, normalized_seq, gb_acc, checked_accessions)
    if match_acc:
        GENBANK_SEQUENCE_SEARCH_CACHE[cache_key] = match_acc
        return match_acc

    uniparc_ids = _search_uniparc_ids(gb_acc)
    for uni_parc_id in uniparc_ids:
        candidate_accessions = _collect_uniprot_accessions_from_uniparc(uni_parc_id, normalized_seq)
        if not candidate_accessions:
            continue
        match_acc = _verify_accessions_by_sequence(
            candidate_accessions, normalized_seq, gb_acc, checked_accessions
        )
        if match_acc:
            GENBANK_SEQUENCE_SEARCH_CACHE[cache_key] = match_acc
            return match_acc

    GENBANK_SEQUENCE_SEARCH_CACHE[cache_key] = None
    return None

# UniProt BLAST configuration
BLAST_API_BASE = f"{API_URL}/blast"
BLAST_POLL_INTERVAL = 3
BLAST_MAX_POLLS = 20


def blast_search_uniprot(seq):
    """Query UniProt BLAST service and return an accession with 100% identity."""
    if not seq:
        return None
    cleaned_seq = "".join(seq.split())
    if not cleaned_seq:
        return None
    payload = {
        "program": "blastp",
        "database": "uniprotkb",
        "sequence": cleaned_seq,
    }
    try:
        response = session.post(f"{BLAST_API_BASE}/run", data=payload, timeout=30)
    except requests.RequestException as exc:
        print(f"[DEBUG] BLAST submission failed: {exc}")
        return None
    try:
        check_response(response)
    except Exception:
        return None
    try:
        job_id = response.json().get("jobId")
    except ValueError:
        job_id = None
    if not job_id:
        print("[DEBUG] BLAST response missing job ID")
        return None

    status_url = f"{BLAST_API_BASE}/status/{job_id}"
    for _ in range(BLAST_MAX_POLLS):
        try:
            status_resp = session.get(status_url, timeout=20)
        except requests.RequestException as exc:
            print(f"[DEBUG] BLAST status error: {exc}")
            return None
        try:
            check_response(status_resp)
        except Exception:
            return None
        try:
            status_json = status_resp.json()
        except ValueError:
            status_json = {}
        status = status_json.get("jobStatus")
        if status in {"NEW", "RUNNING"}:
            time.sleep(BLAST_POLL_INTERVAL)
            continue
        if status and status not in {"FINISHED", "FINISHED_RESULTS", "COMPLETE"}:
            print(f"[DEBUG] BLAST job finished with status {status}")
            return None
        break
    else:
        print("[DEBUG] BLAST job polling exceeded max attempts")
        return None

    result_url = f"{BLAST_API_BASE}/results/{job_id}?format=xml&compressed=false"
    try:
        result_resp = session.get(result_url, timeout=60)
    except requests.RequestException as exc:
        print(f"[DEBUG] BLAST result fetch failed: {exc}")
        return None
    try:
        check_response(result_resp)
    except Exception:
        return None

    content = result_resp.content or b""
    if not content:
        return None
    if (
        result_resp.headers.get("Content-Encoding", "").lower() == "gzip"
        or "gzip" in (result_resp.headers.get("Content-Type", "").lower())
    ):
        try:
            content = gzip.decompress(content)
        except (OSError, EOFError) as exc:
            print(f"[DEBUG] Failed to decompress BLAST results: {exc}")
            return None

    try:
        xml_text = content.decode("utf-8")
    except UnicodeDecodeError:
        print("[DEBUG] Failed to decode BLAST XML payload")
        return None

    seq_length = len(cleaned_seq)
    try:
        records = NCBIXML.parse(StringIO(xml_text))
    except Exception as exc:
        print(f"[DEBUG] Failed to parse BLAST XML: {exc}")
        return None

    for record in records:
        for alignment in getattr(record, "alignments", []) or []:
            for hsp in getattr(alignment, "hsps", []) or []:
                if (
                    hsp.identities == seq_length
                    and hsp.align_length == seq_length
                    and getattr(hsp, "gaps", 0) == 0
                ):
                    accession = getattr(alignment, "accession", None)
                    if accession:
                        return accession
                    hit_id = getattr(alignment, "hit_id", "")
                    if hit_id:
                        parts = hit_id.split("|")
                        if len(parts) >= 2 and parts[1].strip():
                            return parts[1].strip()
                        stripped = hit_id.strip()
                        if stripped:
                            return stripped
    return None


# Setup for batch ID mapping
POLLING_INTERVAL = 3
retries = Retry(total=5, backoff_factor=0.25, status_forcelist=[500, 502, 503, 504])
session = requests.Session()
session.mount("https://", HTTPAdapter(max_retries=retries))

UNIPROT_ENTRY_CACHE: Dict[str, Optional[dict]] = {}
UNIPROT_IDENTICAL_CACHE: Dict[str, Tuple[List[str], List[str]]] = {}

def check_response(response):
    try:
        response.raise_for_status()
    except requests.HTTPError:
        print(response.json())
        raise

def submit_id_mapping(from_db, to_db, ids):
    request = session.post(
        f"{API_URL}/idmapping/run",
        data={"from": from_db, "to": to_db, "ids": ",".join(ids)},
    )
    check_response(request)
    return request.json()["jobId"]

def check_id_mapping_results_ready(job_id):
    while True:
        request = session.get(f"{API_URL}/idmapping/status/{job_id}")
        check_response(request)
        j = request.json()
        if "jobStatus" in j:
            if j["jobStatus"] in ("NEW", "RUNNING"):
                print(f"Retrying in {POLLING_INTERVAL}s")
                time.sleep(POLLING_INTERVAL)
            else:
                raise Exception(j["jobStatus"])
        else:
            return bool(j.get("results") or j.get("failedIds"))


def get_id_mapping_results_link(job_id):
    url = f"{API_URL}/idmapping/details/{job_id}"
    request = session.get(url)
    check_response(request)
    return request.json()["redirectURL"]


def fetch_uniprot_entry(accession: str) -> Optional[dict]:
    accession = accession.strip()
    if not accession:
        return None
    if accession in UNIPROT_ENTRY_CACHE:
        return UNIPROT_ENTRY_CACHE[accession]
    url = f"{API_URL}/uniprotkb/{accession}.json"
    try:
        response = session.get(url, timeout=15)
    except requests.RequestException as exc:
        print(f"[DEBUG] Failed to fetch UniProt entry for {accession}: {exc}")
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
    uni_parc = entry.get('uniParcId')
    if not uni_parc and isinstance(entry, dict):
        extra_attrs = entry.get('extraAttributes')
        if isinstance(extra_attrs, dict):
            uni_parc = extra_attrs.get('uniParcId')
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
    cross_refs = payload.get('uniParcCrossReferences') if isinstance(payload, dict) else []
    for xref in cross_refs or []:
        if not isinstance(xref, dict):
            continue
        database = xref.get('database', '') or ''
        if not database.startswith('UniProtKB/'):
            continue
        acc = xref.get('id')
        if not acc:
            continue
        acc_upper = acc.upper()
        if acc_upper == accession_upper:
            # Skip self; it will be re-added in prioritization helper.
            continue
        is_reviewed = 'Swiss-Prot' in database
        is_active = bool(xref.get('active', False))
        if is_reviewed and is_active:
            reviewed_active.append(acc)
        elif is_reviewed:
            reviewed_inactive.append(acc)
        elif is_active:
            others_active.append(acc)
        else:
            others_inactive.append(acc)
        if acc_upper != accession_upper:
            print(
                f"[DEBUG]     ↳ Found identical accession {acc}"
                f" ({'Swiss-Prot' if is_reviewed else 'TrEMBL'};"
                f" {'active' if is_active else 'inactive'})"
            )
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
    """Return a deduplicated accession list prioritizing primary then reviewed IDs."""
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
        with open(destination, 'wb') as fh:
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
        print(f"[DEBUG]   → Timeout contacting AlphaFold API for {accession}")
        return None
    except requests.RequestException as exc:
        print(f"[DEBUG]   → Request error contacting AlphaFold API for {accession}: {exc}")
        return None
    if response.status_code == 404:
        print(f"[DEBUG]   → AlphaFold model not found for {accession}")
        return None
    if response.status_code == 400:
        print(f"[DEBUG]   → AlphaFold request rejected for {accession}")
        return None
    if response.status_code != 200:
        print(f"[DEBUG]   → AlphaFold API returned status {response.status_code} for {accession}")
        return None
    try:
        payload = response.json()
    except ValueError:
        print(f"[DEBUG]   → Invalid JSON from AlphaFold API for {accession}")
        return None
    if not isinstance(payload, list) or not payload:
        print(f"[DEBUG]   → Empty AlphaFold response for {accession}")
        return None
    entry = payload[0] if isinstance(payload[0], dict) else None
    if not entry:
        print(f"[DEBUG]   → Unexpected AlphaFold entry format for {accession}")
        return None
    pdb_url = entry.get('pdbUrl')
    if not pdb_url:
        print(f"[DEBUG]   → No PDB URL available for {accession}")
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



def load_local_sequences(fasta_path: str) -> Dict[str, str]:
    """Return sequences keyed by FASTA identifier."""
    sequences: Dict[str, str] = {}
    for record in SeqIO.parse(fasta_path, "fasta"):
        sequences[record.id] = str(record.seq)
    return sequences


def collect_genbank_candidates(enzyme_db: dict) -> Set[str]:
    """Return GenBank accessions needing UniProt mapping."""
    candidates: Set[str] = set()
    enzymes = enzyme_db.get("enzymes", {})
    for entry in enzymes.values():
        seq_ids = entry.get("sequence_ids", {}) or {}
        uniprot_id = seq_ids.get("UNIPROT_ID", NA)
        if uniprot_id and uniprot_id != NA:
            continue
        gb_acc = seq_ids.get("GENBANK_PROT", NA)
        if gb_acc and gb_acc != NA:
            candidates.add(gb_acc)
    return candidates


def batch_map_genbank_to_uniprot(genbank_ids: Set[str]) -> Dict[str, str]:
    """Resolve GenBank accessions to UniProt accessions via batch mapping."""
    if not genbank_ids:
        return {}
    job_id = submit_id_mapping(
        "EMBL-GenBank-DDBJ_CDS",
        "UniProtKB",
        list(genbank_ids),
    )
    if not check_id_mapping_results_ready(job_id):
        return {}
    link = get_id_mapping_results_link(job_id)
    response = session.get(link)
    check_response(response)
    try:
        json_results = response.json()
    except ValueError:
        return {}
    mapping: Dict[str, str] = {}
    for entry in json_results.get("results", []):
        if not isinstance(entry, dict):
            continue
        source = entry.get("from")
        target = entry.get("to") or {}
        accession = target.get("primaryAccession") if isinstance(target, dict) else None
        if source and accession:
            mapping[source] = accession
    return mapping


def record_uniprot_resolution(
    enz_entry: dict,
    seq_ids: Dict[str, str],
    accession: str,
    source: str,
) -> UniProtResolution:
    """Persist UniProt accession and provenance on the enzyme entry."""
    seq_ids["UNIPROT_ID"] = accession
    additional = ensure_additional_metadata(enz_entry)
    additional["UNIPROT_ID_SOURCE"] = source
    return UniProtResolution(accession=accession, provenance=source)


def resolve_with_existing_uniprot(enz_entry: dict, seq_ids: Dict[str, str]) -> Optional[UniProtResolution]:
    """Return existing UniProt resolution when already annotated."""
    accession = seq_ids.get("UNIPROT_ID")
    if not accession or accession == NA:
        return None
    additional = ensure_additional_metadata(enz_entry)
    source = additional.get("UNIPROT_ID_SOURCE")
    if not source:
        source = "existing_record"
        additional["UNIPROT_ID_SOURCE"] = source
    else:
        seq_ids.pop("UNIPROT_ID_SOURCE", None)
    return UniProtResolution(accession=accession, provenance=source)


def resolve_with_genbank(
    enz_entry: dict,
    seq_ids: Dict[str, str],
    local_seq: Optional[str],
    mapped_up: Dict[str, str],
) -> Optional[UniProtResolution]:
    """Resolve UniProt accession by leveraging the GenBank protein id."""
    gb_acc = seq_ids.get("GENBANK_PROT")
    if not gb_acc or gb_acc == NA:
        return None
    if local_seq:
        matched = find_uniprot_by_genbank(gb_acc, local_seq)
        if matched:
            return record_uniprot_resolution(enz_entry, seq_ids, matched, "genbank_sequence_lookup")
    mapped = mapped_up.get(gb_acc)
    if mapped:
        return record_uniprot_resolution(enz_entry, seq_ids, mapped, "genbank_batch_mapping")
    return None


def resolve_with_sequence(
    enz_entry: dict,
    seq_ids: Dict[str, str],
    local_seq: Optional[str],
) -> Optional[UniProtResolution]:
    """Use UniProt BLAST as a last resort based on the local sequence."""
    if not local_seq:
        return None
    accession = blast_search_uniprot(local_seq)
    if accession:
        return record_uniprot_resolution(enz_entry, seq_ids, accession, "sequence_blast")
    return None


def resolve_uniprot_id(
    enz_entry: dict,
    seq_ids: Dict[str, str],
    local_seq: Optional[str],
    mapped_up: Dict[str, str],
) -> Optional[UniProtResolution]:
    """Determine the best UniProt accession for the enzyme entry."""
    resolution = resolve_with_existing_uniprot(enz_entry, seq_ids)
    if resolution:
        return resolution
    resolution = resolve_with_genbank(enz_entry, seq_ids, local_seq, mapped_up)
    if resolution:
        return resolution
    return resolve_with_sequence(enz_entry, seq_ids, local_seq)


def ensure_additional_metadata(enz_entry: dict) -> Dict[str, object]:
    """Return additional_metadata dict, creating it when missing."""
    additional = enz_entry.get("additional_metadata")
    if not isinstance(additional, dict):
        additional = {}
        enz_entry["additional_metadata"] = additional
    return additional




def prepare_structure_directory(structures_dir: str, fasta_id: str) -> str:
    """Return path to per-enzyme structure folder, creating it as needed."""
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
    """Download structures for the given accession and return file paths."""
    structure_files: List[str] = []

    pdb_ids = get_pdb_ids_from_uniprot(accession)
    for pdb_id in pdb_ids:
        pdb_url = f"https://files.rcsb.org/download/{pdb_id}.pdb"
        destination = os.path.join(struct_folder, f"{pdb_id}.pdb")
        try:
            with urlrequest.urlopen(pdb_url, timeout=10) as resp:
                data = resp.read()
            with open(destination, "wb") as fh:
                fh.write(data)
            structure_files.append(destination)
        except urlerror.HTTPError:
            failure_log.append({
                "fasta_id": fasta_id,
                "method": "DownloadPDB",
                "error": f"Could not fetch {pdb_id}.pdb",
            })

    identical_reviewed, identical_others = get_identical_uniprot_ids(accession)
    candidate_accessions = build_prioritized_accessions(accession, identical_reviewed, identical_others)
    if not candidate_accessions:
        candidate_accessions = [accession]
    else:
        preview = ", ".join(candidate_accessions[:5])
        if len(candidate_accessions) > 5:
            preview += ", ..."
        print(
            f"[DEBUG]   → Structure accession priority list ({len(candidate_accessions)} total): {preview}"
        )

    af_path = None
    for acc in candidate_accessions:
        af_path = download_alphafold_model(acc, struct_folder)
        if af_path:
            if acc != accession:
                print(f"[DEBUG]   → Using AlphaFold model from identical accession {acc}")
            structure_files.append(af_path)
            break

    if not af_path:
        for acc in candidate_accessions:
            swiss_path = download_swissmodel_structure(acc, struct_folder)
            if swiss_path:
                if acc != accession:
                    print(f"[DEBUG]   → Retrieved SWISS-MODEL structure using accession {acc}")
                structure_files.append(swiss_path)
                break

    if not structure_files:
        failure_log.append({
            "fasta_id": fasta_id,
            "method": "StructureUnavailable",
            "error": "No structure found via PDB, AlphaFold, or SWISS-MODEL",
        })

    return structure_files

def main():
    parser = argparse.ArgumentParser(
        description="Build a directory of structure files (PDB/AlphaFold) for each enzyme."
    )
    parser.add_argument(
        "-e", "--enz_db", required=True,
        help="Path to input enzyme JSON database."
    )
    parser.add_argument(
        "-o", "--output_enz_db", required=True,
        help="Path to write updated enzyme JSON (with structure annotations)."
    )
    parser.add_argument(
        "-s", "--structures_dir", default="structures",
        help="Directory under which to create per-fasta_id subfolders."
    )
    parser.add_argument(
        "-f", "--fasta_file", required=True,
        help="Path to FASTA file containing all sequences (headers = fasta_id)."
    )
    parser.add_argument(
        "-p", "--person", required=True,
        help="Initials or name of the person running the script (for logging)."
    )
    args = parser.parse_args()

    local_seqs = load_local_sequences(args.fasta_file)
    enzyme_db = load_enzyme_db(args.enz_db)

    genbank_candidates = collect_genbank_candidates(enzyme_db)
    mapped_up = batch_map_genbank_to_uniprot(genbank_candidates)

    ensure_dir(args.structures_dir)

    failed_downloads: List[Dict[str, str]] = []

    for enz_id, enz_entry in enzyme_db.get("enzymes", {}).items():
        fasta_id = enz_entry.get("fasta_id", NA)
        if not fasta_id or fasta_id == NA:
            continue

        struct_folder = prepare_structure_directory(args.structures_dir, fasta_id)
        seq_ids = enz_entry.setdefault("sequence_ids", {})
        local_seq = local_seqs.get(fasta_id)

        resolution = resolve_uniprot_id(enz_entry, seq_ids, local_seq, mapped_up)

        if resolution:
            structure_files = download_structures_for_uniprot(
                resolution.accession,
                struct_folder,
                fasta_id,
                failed_downloads,
            )
            enz_entry["structure_files"] = structure_files
        else:
            enz_entry["structure_files"] = []
            failed_downloads.append({
                "fasta_id": fasta_id,
                "method": "No_confirmed_UniProt",
                "error": "No matching UniProt ID found",
            })

    with open(args.output_enz_db, "w") as out_f:
        json.dump(enzyme_db, out_f, indent=2)

    try:
        with open(args.output_enz_db, "r+") as out_f:
            data = json.load(out_f)
            data.setdefault("log", {})["build_structures_database"] = {
                "time": datetime.now().isoformat(),
                "person": args.person,
                "input_db": args.enz_db,
                "structures_dir": args.structures_dir,
                "failed_downloads": failed_downloads
            }
            out_f.seek(0)
            json.dump(data, out_f, indent=2)
            out_f.truncate()
    except Exception as e:
        print(f"Warning: could not append log metadata: {e}")

    print(f"Done. Updated enzyme DB written to {args.output_enz_db}")
    if failed_downloads:
        print(f"Some downloads failed ({len(failed_downloads)}); see 'failed_downloads' in log.")


if __name__ == "__main__":
    main()
