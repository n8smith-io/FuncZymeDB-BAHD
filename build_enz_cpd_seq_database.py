#!/usr/bin/env python3
"""
Builds an enzyme, compound, and activity database with optional sequence handling.

This script performs the following steps:
  1. Read a standardized compound TSV file (with COMPOUND_TYPE for donor, acceptor, product).
  2. Read an enzyme activity TSV file (with SUBSTRATE, DONOR, ACCEPTOR, PRODUCT columns).
  3. Build or update a JSON database of enzymes, reactions, and compounds.
  4. Optionally fetch sequences from NCBI using GENBANK_PROT accessions (--fetch_seqs).
  5. Optionally append manually curated FASTA sequences for enzymes marked manual_seq (--manual_fasta).
  6. Optionally merge duplicate sequences in-place in the final FASTA file using seqkit (--merge_seqs).
  7. Output a final JSON file (--output_file) and a final FASTA file (--output_fasta).

Usage example:
python build_enz_cpd_seq_database.py \
  --compound_file BAHDv5_compound_data.tsv \
  --enzyme_file BAHDv5_activity_data.tsv \
  --output_file BAHDv5.json \
  --output_fasta BAHDv5.fasta \
  --person NS \
  --fetch_seqs --ncbi_email nss97@cornell.edu --seq_db protein \
  --manual_fasta BAHDv5_manual_sequences.fasta \
  --merge_seqs --merge_log BAHDv5_seq_merge.log
"""

import argparse
import csv
import json
import sys
import subprocess
import re
import os
from collections import defaultdict
from typing import Dict, Set, Optional, List, Tuple
from Bio import Entrez
from datetime import datetime

NA = "NA"

# =============================================================================
# Define the data model classes
# =============================================================================

class Compound:
    """
    Represents a chemical compound with a canonical name, alternative names,
    chemical identifiers (INCHIKEY, PubChem, ChEBI), and various flags for
    donor/acceptor roles and structural features (aromatic/aliphatic).
    """
    def __init__(self, canonical_name: str, inchi_key: str = NA,
                 pubchem_id: str = NA, chebi_id: str = NA,
                 smiles: str = NA, verified_smiles: str = NA,
                 aromatic: bool = False, aliphatic: bool = False,
                 compound_type: str = NA,
                 compound_notes: str = NA, verified_by: str = NA,
                 row_index: Optional[Set[str]] = None,
                 alternative_names: Optional[Set[str]] = None,
                 classification: Optional[Dict[str, str]] = None):
        self.canonical_name = canonical_name
        # Store alternative names as a set (canonical name is always included)
        self.alternative_names = alternative_names if alternative_names else {canonical_name}
        self.inchi_key = inchi_key
        self.pubchem_id = pubchem_id
        self.chebi_id = chebi_id
        self.smiles = smiles
        self.verified_smiles = verified_smiles
        self.aromatic = aromatic
        self.aliphatic = aliphatic
        # Set role flags based on compound_type (case-insensitive)
        self.is_donor = compound_type.strip().lower() == "donor"
        self.is_acceptor = compound_type.strip().lower() == "acceptor"
        self.is_product = compound_type.strip().lower() == "product"
        self.compound_notes = compound_notes
        self.verified_by = verified_by
        self.row_index = row_index if row_index else set()
        self.classification = classification if classification else {}

    def add_alternative_names(self, names: Set[str]):
        """Add new alternative names."""
        self.alternative_names.update(names)
    
    def add_row_index(self, index: str):
        """Add a source INDEX (from the original data) to the set."""
        if index and index != NA:
            self.row_index.add(index)
    
    def update_role(self, compound_type: str):
        """Update role flags (donor/acceptor) based on compound_type string."""
        stype = compound_type.strip().lower()
        if stype == "donor":
            self.is_donor = True
        elif stype == "acceptor":
            self.is_acceptor = True

    def to_dict(self) -> Dict:
        """Return a dictionary representation for JSON export."""
        return {
            "canonical_name": self.canonical_name,
            "alternative_names": list(self.alternative_names),
            "inchi_key": self.inchi_key,
            "pubchem_id": self.pubchem_id,
            "chebi_id": self.chebi_id,
            "smiles": self.smiles,
            "verified_smiles": self.verified_smiles,
            "aromatic": self.aromatic,
            "aliphatic": self.aliphatic,
            "is_donor": self.is_donor,
            "is_acceptor": self.is_acceptor,
            "is_product": self.is_product,
            "compound_notes": self.compound_notes,
            "verified_by": self.verified_by,
            "row_index": list(self.row_index),
            "classification": self.classification
        }
    
    def __hash__(self):
        # Use lower-case canonical name for uniqueness in sets.
        return hash(self.canonical_name.lower())
    
    def __eq__(self, other):
        if not isinstance(other, Compound):
            return False
        return self.canonical_name.lower() == other.canonical_name.lower()
    
class Enzyme:
    """
    Represents an enzyme with its identifying information. The unique enzyme id is computed as
    <ENZYME_COMMON_NAME>_<GENBANK_PROT> (or using UNIPROT_ID/ALT_ID/NA as fallbacks). The original row
    INDEX values are stored in row_index for traceability.
    """
    def __init__(self, common_name: str = NA, full_name: str = NA, organism: str = NA,
                 citation: Optional[Dict[str, str]] = None,
                 sequence_ids: Optional[Dict[str, str]] = None,
                 additional_metadata: Optional[Dict[str, str]] = None,
                 initial_row_index: str = NA,
                 manual_seq: bool = False):
        self.common_name = common_name
        self.full_name = full_name
        self.organism = organism
        self.citations = []
        if citation and citation.get("DOI", NA) != NA:
            self.citations.append({
                "DOI": citation.get("DOI", NA),
                "TITLE": citation.get("TITLE", NA),
                "PMID": citation.get("PMID", NA),
                "row_index": {initial_row_index}
            })
        self.sequence_ids = sequence_ids if sequence_ids else {}
        self.additional_metadata = additional_metadata if additional_metadata else {}
        self.orthology_data = {
            "orthologous_group": NA,
            "panther_family": NA,
            "panther_subfamily": NA,
            "clade": NA
        }
        self.row_index: Set[str] = {initial_row_index}
        if self.sequence_ids.get("GENBANK_PROT", NA) != NA:
            self.enzyme_id = f"{self.common_name}_{self.sequence_ids.get('GENBANK_PROT')}"
        elif self.sequence_ids.get("UNIPROT_ID", NA) != NA:
            self.enzyme_id = f"{self.common_name}_{self.sequence_ids.get('UNIPROT_ID')}"
        elif self.sequence_ids.get("ALT_ID", NA) != NA:
            self.enzyme_id = f"{self.common_name}_{self.sequence_ids.get('ALT_ID')}"
        else:
            self.enzyme_id = f"{self.common_name}_NA"
        self.reactions: Set["Reaction"] = set()
        self.associated_compounds: Set[Compound] = set()
        self.manual_seq = manual_seq
        # fasta_id Initially, it is set to NA. If this is not NA, the enzyme has a sequence.
        self.fasta_id = NA

    def add_reaction(self, reaction: "Reaction"):
        """Add a Reaction to this enzyme and update associated compounds."""
        self.reactions.add(reaction)
        self.row_index.add(reaction.row_index)  # Use row_index here instead of reaction.index
        for comp in reaction.get_participant_compounds():
            self.associated_compounds.add(comp)

    def to_dict(self) -> Dict:
        """Return a dictionary representation for JSON export."""
        return {
            "enzyme_id": self.enzyme_id,
            "common_name": self.common_name,
            "full_name": self.full_name,
            "organism": self.organism,
            "citations": [ {**cit, "row_index": list(cit["row_index"])} for cit in self.citations ],
            "sequence_ids": self.sequence_ids,
            "additional_metadata": self.additional_metadata,
            "orthology_data": self.orthology_data,  # New line added
            "row_index": list(self.row_index),
            "reactions": [rxn.row_index for rxn in self.reactions],
            "associated_compounds": [comp.canonical_name for comp in self.associated_compounds],
            "manual_seq": self.manual_seq,
            "fasta_id": self.fasta_id
        }

class Reaction:
    """
    Represents a reaction catalyzed by an enzyme. The original row INDEX is stored in row_index.
    """
    def __init__(self, row_index: str, enzyme: Enzyme,
                 substrates: Optional[Set[Compound]] = None,
                 donors: Optional[Set[Compound]] = None,
                 acceptors: Optional[Set[Compound]] = None,
                 products: Optional[Set[Compound]] = None,
                 reaction_metadata: Optional[Dict[str, str]] = None,
                 rhea_id: str = NA,
                 reaction_specific_id: str = NA):
        self.row_index = row_index  # Unique row index from the source
        self.enzyme = enzyme
        self.substrates = substrates if substrates else set()
        self.donors = donors if donors else set()
        self.acceptors = acceptors if acceptors else set()
        self.products = products if products else set()
        self.reaction_metadata = reaction_metadata if reaction_metadata else {}
        self.rhea_id = rhea_id
        self.reaction_specific_id = reaction_specific_id

    def get_participant_compounds(self) -> Set[Compound]:
        """Return the union of all compound participants."""
        return self.substrates.union(self.donors, self.acceptors, self.products)
    
    def to_dict(self) -> Dict:
        return {
            "reaction_index": self.row_index,
            "enzyme_id": self.enzyme.enzyme_id,
            "substrates": [comp.canonical_name for comp in self.substrates],
            "donors": [comp.canonical_name for comp in self.donors],
            "acceptors": [comp.canonical_name for comp in self.acceptors],
            "products": [comp.canonical_name for comp in self.products],
            "reaction_metadata": self.reaction_metadata,
            "rhea_id": self.rhea_id,
            "reaction_specific_id": self.reaction_specific_id
        }
    
    def __hash__(self):
        return hash(self.row_index)

    def __eq__(self, other):
        if not isinstance(other, Reaction):
            return False
        return self.row_index == other.row_index

# =============================================================================
# Functions for parsing and ingesting data
# =============================================================================

def parse_compound_str(compound_str: str, role: Optional[str] = None,
                         index: Optional[str] = NA) -> Set[Compound]:
    """
    Parse a compound string of the format:
      <name> | CID:<pubchem> | <INCHIKEY> | CHEBI:<chebi>
    Compounds are separated by " ; ".
    Optionally, a role (e.g. donor, acceptor) can be provided to set corresponding flags.
    The source index is added for traceability.
    Returns a set of Compound objects.
    """
    compounds = set()
    if compound_str.strip() == "" or compound_str.strip().upper() == NA:
        compounds.add(Compound(NA))
        return compounds

    for comp_part in compound_str.split(";"):
        parts = [p.strip() for p in comp_part.split("|")]
        if len(parts) != 4:
            continue
        name = parts[0] if parts[0] else NA
        pubchem = parts[1].replace("CID:", "").strip() if "CID:" in parts[1] else NA
        inchi_key = parts[2] if parts[2] else NA
        chebi = parts[3].replace("CHEBI:", "").strip() if "CHEBI:" in parts[3] else NA
        compound = Compound(canonical_name=name,
                            inchi_key=inchi_key,
                            pubchem_id=pubchem,
                            chebi_id=chebi)
        compound.add_row_index(index)
        if role:
            compound.update_role(role)
        compounds.add(compound)
    return compounds

def import_substrate_file(filename: str) -> Tuple[Dict[str, Compound], Dict[str, Compound]]:
    """
    Reads the standardized substrate TSV file and returns:
      - compound_registry: Dictionary of Compound objects keyed by their canonical name.
      - name_lookup: Dictionary mapping lower-case names (canonical and alternatives) to the Compound.
    """
    compound_registry: Dict[str, Compound] = {}
    name_lookup: Dict[str, Compound] = {}

    try:
        with open(filename, newline="", encoding="utf-8-sig", errors="replace") as tsvfile:
            reader = csv.DictReader(tsvfile, delimiter="\t")
            for row in reader:
                names_list = [name.strip() for name in row["COMPOUND_NAME"].split(";") if name.strip()]
                if not names_list:
                    continue
                canonical = names_list[0]
                alternative_names = set(names_list)
                aromatic = row.get("AROMATIC", "0").strip() == "1"
                aliphatic = row.get("ALIPHATIC", "0").strip() == "1"
                compound_type = row.get("COMPOUND_TYPE", NA)
                comp = Compound(
                    canonical_name=canonical,
                    alternative_names=alternative_names,
                    inchi_key=row.get("INCHIKEY", NA).strip(),
                    pubchem_id=row.get("CID", NA).replace("CID:", "").strip(),
                    chebi_id=row.get("CHEBI", NA).replace("CHEBI:", "").strip(),
                    smiles=row.get("SMILES", NA).strip(),
                    verified_smiles=row.get("VERIFIED_SMILES", NA).strip(),
                    aromatic=aromatic,
                    aliphatic=aliphatic,
                    compound_type=compound_type,
                    compound_notes=row.get("COMPOUND_NOTES", NA).strip(),
                    verified_by=row.get("VERIFIED_BY", NA).strip(),
                    row_index={row.get("ROW_ID", NA)}
                )
                key_lower = canonical.lower()
                if key_lower in name_lookup:
                    existing_comp = name_lookup[key_lower]
                    existing_comp.add_row_index(row.get("ROW_ID", NA))
                    existing_comp.update_role(compound_type)
                    comp = existing_comp
                else:
                    compound_registry[canonical] = comp
                    for n in names_list:
                        name_lookup[n.lower()] = comp
    except Exception as e:
        print(f"Error reading substrate file {filename}: {e}")
        sys.exit(1)
    return compound_registry, name_lookup

def ingest_enzyme_record(record: Dict[str, str],
                           enzyme_registry: Dict[str, Enzyme],
                           compound_registry: Dict[str, Compound],
                           name_lookup: Dict[str, Compound],
                           nonmatch_logs: Dict[str, Set[str]]):
    row_index = record.get("INDEX", NA)
    common_name = record.get("ENZYME_COMMON_NAME", NA)
    full_name = record.get("ENZYME_FULL_NAME", NA)
    organism = record.get("SPECIES", NA)

    citation = {
        "DOI": record.get("DOI", NA),
        "TITLE": record.get("TITLE", NA),
        "PMID": record.get("PMID", NA)
    }

    sequence_ids = {
        "GENBANK_PROT": record.get("GENBANK_PROT", NA),
        "GENBANK_NUC": record.get("GENBANK_NUC", NA),
        "UNIPROT_ID": record.get("UNIPROT_ID", NA),
        "SWISSPROT_ID": record.get("SWISSPROT_ID", NA),
        "ALT_ID": record.get("ALT_ID", NA)
    }

    additional_metadata = {
        "FAMILY": record.get("FAMILY", NA),
        "KINGDOM": record.get("KINGDOM", NA),
        "PFAM_DOMAIN": record.get("PFAM_DOMAIN", NA),
        "EC_NUMBER": record.get("EC_NUMBER", NA)
    }

    manual_seq = record.get("manual_seq?", NA).strip().lower() in {"1", "true", "yes"}

    if sequence_ids.get("GENBANK_PROT", NA) != NA:
        unique_id = f"{common_name}_{sequence_ids.get('GENBANK_PROT')}"
    elif sequence_ids.get("UNIPROT_ID", NA) != NA:
        unique_id = f"{common_name}_{sequence_ids.get('UNIPROT_ID')}"
    elif sequence_ids.get("ALT_ID", NA) != NA:
        unique_id = f"{common_name}_{sequence_ids.get('ALT_ID')}"
    else:
        unique_id = f"{common_name}_NA"

    unique_id = sanitize_id(unique_id)

    if unique_id in enzyme_registry:
        enzyme = enzyme_registry[unique_id]
        enzyme.row_index.add(row_index)
        updated = False
        for cit in enzyme.citations:
            if cit["DOI"] == citation["DOI"] and cit["TITLE"] == citation["TITLE"] and cit["PMID"] == citation["PMID"]:
                cit["row_index"].add(row_index)
                updated = True
                break
        if not updated and citation.get("DOI", NA) != NA:
            enzyme.citations.append({
                "DOI": citation.get("DOI", NA),
                "TITLE": citation.get("TITLE", NA),
                "PMID": citation.get("PMID", NA),
                "row_index": {row_index}
            })
    else:
        enzyme = Enzyme(common_name, full_name, organism,
                        citation, sequence_ids, additional_metadata,
                        initial_row_index=row_index,
                        manual_seq=manual_seq)
        enzyme_registry[unique_id] = enzyme

    rhea_id = record.get("RHEA_ID", NA)

    def match_and_update(compounds: Set[Compound], col_name: str) -> Set[Compound]:
        matched = set()
        for comp in compounds:
            key = comp.canonical_name.lower()
            if key in name_lookup:
                substrate_comp = name_lookup[key]
                substrate_comp.add_row_index(row_index)
                if comp.is_donor:
                    substrate_comp.is_donor = True
                if comp.is_acceptor:
                    substrate_comp.is_acceptor = True
                matched.add(substrate_comp)
                # The two lines of code below this comment may result in a compound being identified as both a product and another compound type
                # This may be appropriate, but I haven't yet made a final determination
                if col_name == "PRODUCT":
                    substrate_comp.is_product = True
            else:
                nonmatch_logs[col_name].add(comp.canonical_name)
                matched.add(comp)
                # any brand‐new compound from the PRODUCT column is a product
                if col_name == "PRODUCT":
                    comp.is_product = True
                compound_registry[comp.canonical_name] = comp
                name_lookup[comp.canonical_name.lower()] = comp
        return matched

    substrates = match_and_update(parse_compound_str(record.get("SUBSTRATE", NA), index=row_index), "SUBSTRATE")
    donors = match_and_update(parse_compound_str(record.get("DONOR", NA), role="donor", index=row_index), "DONOR")
    acceptors = match_and_update(parse_compound_str(record.get("ACCEPTOR", NA), role="acceptor", index=row_index), "ACCEPTOR")
    products = match_and_update(parse_compound_str(record.get("PRODUCT", NA), index=row_index), "PRODUCT")

    all_compounds = substrates.union(donors, acceptors, products)
    sorted_names = sorted(comp.canonical_name for comp in all_compounds if comp.canonical_name != NA)
    reaction_specific_id = "_+_".join(sorted_names) if sorted_names else NA
    reaction_metadata = {"row_index": row_index}

    reaction = Reaction(
        row_index, 
        enzyme,
        substrates=substrates,
        donors=donors,
        acceptors=acceptors,
        products=products,
        reaction_metadata=reaction_metadata,
        rhea_id=rhea_id,
        reaction_specific_id=reaction_specific_id
    )
    enzyme.add_reaction(reaction)

def export_data(enzyme_registry: Dict[str, Enzyme],
                compound_registry: Dict[str, Compound],
                filename: str):
    """
    Exports the enzyme, compound, and reaction registries to a JSON file.
    Reactions are aggregated from each enzyme's reaction set and stored as a dictionary
    keyed by the reaction's row_index.
    """
    reactions = {}
    for enzyme in enzyme_registry.values():
        for rxn in enzyme.reactions:
            reactions[rxn.row_index] = rxn.to_dict()

    data = {
        "enzymes": {eid: enzyme.to_dict() for eid, enzyme in enzyme_registry.items()},
        "compounds": {name: comp.to_dict() for name, comp in compound_registry.items()},
        "reactions": reactions
    }
    try:
        with open(filename, "w") as f:
            json.dump(data, f, indent=2)
        print(f"Data successfully exported to {filename}")
    except Exception as e:
        print(f"Error exporting data to {filename}: {e}")

def update_fasta_ids(enzyme_registry: Dict[str, Enzyme], header_mapping: Dict[str, str]) -> None:
    """
    Update the fasta_id attribute for each enzyme based on the merged header mapping.
    This ensures that all enzymes with identical sequences will have the same fasta_id,
    even if that differs from their original enzyme_id.
    """
    for enzyme in enzyme_registry.values():
        if enzyme.fasta_id != NA:
            # Look up the current fasta_id in the mapping; if found, update it.
            enzyme.fasta_id = header_mapping.get(enzyme.fasta_id, enzyme.fasta_id)

def sanitize_id(s: str) -> str:
    """
    Remove non-ASCII characters from the given string.
    This helps ensure that the unique identifiers used as JSON keys are clean.
    """
    return s.encode("ascii", "ignore").decode("ascii")

# =============================================================================
# Functions for sequence fetching
# =============================================================================

def fetch_fasta(accession: str, db: str) -> Optional[str]:
    """Fetch the FASTA record for a given GenBank accession."""
    try:
        handle = Entrez.efetch(db=db, id=accession, rettype="fasta", retmode="text")
        fasta_data = handle.read()
        handle.close()
        return fasta_data
    except Exception as e:
        print(f"Error fetching {accession}: {e}")
        return None

def fetch_sequences_for_enzymes(enzyme_registry: Dict[str, Enzyme], output_fasta: str, email: str, db: str) -> None:
    """
    Fetch FASTA sequences for enzymes using only the GENBANK_PROT accession.
    When a sequence is successfully fetched, update the GENBANK_PROT field with the refined accession,
    and recompute enzyme_id and fasta_id accordingly.
    Skip enzymes with manual_seq True.
    """
    Entrez.email = email
    with open(output_fasta, "w") as outfile, open("failed_seq_fetches.log", "w") as logf:
        for enzyme in enzyme_registry.values():
            # Only fetch if GENBANK_PROT is available and manual_seq is False.
            accession = enzyme.sequence_ids.get("GENBANK_PROT", NA)
            if enzyme.manual_seq or accession == NA:
                continue  # Skip manual sequences or those without a valid GENBANK_PROT accession.
            print(f"Fetching sequence for {enzyme.enzyme_id} (accession: {accession})")
            result = fetch_fasta(accession, db)
            candidate = accession
            # Attempt to clean candidate if necessary:
            if result is None:
                candidate = candidate.replace("�", "")
                if candidate != accession:
                    print(f"Retrying with � removed: {candidate}")
                    result = fetch_fasta(candidate, db)
            if result is None:
                m = re.search(r'\.(\d+)$', candidate)
                if m and m.group(1) != "1":
                    candidate = re.sub(r'\.(\d+)$', ".1", candidate)
                    print(f"Retrying with non-1 integer replaced: {candidate}")
                    result = fetch_fasta(candidate, db)
            if result is None:
                if not re.search(r'\.\d+$', candidate):
                    candidate = candidate + ".1"
                    print(f"Retrying with .1 appended: {candidate}")
                    result = fetch_fasta(candidate, db)
            if result:
                # Update the enzyme's GENBANK_PROT with the refined accession.
                refined_accession = candidate
                enzyme.sequence_ids["GENBANK_PROT"] = refined_accession
                # Recompute enzyme_id and update fasta_id accordingly.
                enzyme.enzyme_id = sanitize_id(f"{enzyme.common_name}_{refined_accession}")
                enzyme.fasta_id = enzyme.enzyme_id
                # Update FASTA header to match the new enzyme_id.
                lines = result.splitlines()
                new_header = f">{enzyme.enzyme_id}"
                lines[0] = new_header
                new_fasta = "\n".join(lines)
                outfile.write(new_fasta)
                if not new_fasta.endswith("\n"):
                    outfile.write("\n")
            else:
                logf.write(f"{accession}\n")
            #time.sleep(0.01)
    print(f"All sequences have been written to {output_fasta}")
    print("Failed fetches have been logged to failed_seq_fetches.log")

def import_manual_sequences(manual_fasta: str, enzyme_registry: Dict[str, Enzyme]) -> None:
    """
    Import manual sequences from a FASTA file and update the fasta_id attribute for enzymes with manual_seq True.
    The FASTA file should have headers matching the enzyme_id (without the leading '>').
    """
    manual_sequences = {}
    with open(manual_fasta, "r", encoding="utf-8", errors="replace") as f:
        header = None
        seq_lines = []
        for line in f:
            line = line.rstrip("\n")
            if line.startswith(">"):
                if header is not None:
                    manual_sequences[header] = "".join(seq_lines)
                header = line[1:].strip()  # Remove ">"
                seq_lines = []
            else:
                seq_lines.append(line)
        if header is not None:
            manual_sequences[header] = "".join(seq_lines)
    
    # Update enzyme records: for each enzyme with manual_seq True, update fasta_id if a manual sequence is provided.
    for enzyme in enzyme_registry.values():
        if enzyme.manual_seq:
            if enzyme.enzyme_id in manual_sequences:
                # Update fasta_id to be the manual header (which should match enzyme_id).
                enzyme.fasta_id = enzyme.enzyme_id
                print(f"Updated manual sequence for enzyme: {enzyme.enzyme_id}")
            else:
                print(f"Warning: No manual sequence found for enzyme: {enzyme.enzyme_id}")

# =============================================================================
# Functions for duplicate sequence merging
# =============================================================================

def get_fasta_tab(input_fasta: str) -> List[str]:
    """
    Use seqkit to convert the FASTA file to a tab-delimited format.
    The output is expected to have two columns: header and sequence.
    """
    try:
        result = subprocess.check_output(["seqkit", "fx2tab", input_fasta],
                                         universal_newlines=True)
        return result.strip().splitlines()
    except subprocess.CalledProcessError as e:
        sys.exit("Error running seqkit: " + str(e))
    except FileNotFoundError:
        sys.exit("seqkit not found. Please install seqkit and ensure it is in your PATH.")

def sort_headers(headers: List[str]) -> List[str]:
    """
    Sort a list of FASTA headers by fewest underscores,
    then by length, then lexicographically.
    """
    # 1) find minimal underscore count
    min_unders = min(h.count("_") for h in headers)
    candidates = [h for h in headers if h.count("_") == min_unders]
    # 2) sort by (length, lexicographic)
    return sorted(candidates, key=lambda x: (len(x), x))

def choose_best_header(headers: List[str], manual_merge_dict: Dict[str, str] = None) -> str:
    """
    Given a list of headers (from the same species group for an identical sequence), choose the best header.
    The process:
      1. Filter candidates by the fewest underscore characters.
      2. Reorder candidates by length (shortest first) and lexicographical order.
      3. Compute a candidate key as "|".join(candidates_sorted).
      4. If a manual merge dictionary is provided and the key exists, return the stored selection.
      5. Otherwise, prompt the user for input.
         If the user input is invalid, default to the first (shortest) candidate.
    Returns the chosen header as a string.
    """
    candidates_sorted = sort_headers(headers)
    candidate_key = "|".join(candidates_sorted)
    
    if manual_merge_dict is not None and candidate_key in manual_merge_dict:
        chosen = manual_merge_dict[candidate_key]
        print(f"Automatically applying saved merge choice for headers [{candidate_key}]: {chosen}")
        return chosen
    
    if len(candidates_sorted) == 1:
        return candidates_sorted[0]
    else:
        print("Multiple tied headers found:")
        for idx, cand in enumerate(candidates_sorted, start=1):
            print(f"{idx}: {cand}")
        selection = input("Enter the number of the best header: ")
        try:
            selection_idx = int(selection) - 1
            if selection_idx < 0 or selection_idx >= len(candidates_sorted):
                raise ValueError("Selection index out of range")
            chosen = candidates_sorted[selection_idx]
            manual_log = f"Manual selection for tied headers [{candidate_key}]: {', '.join(candidates_sorted)}. Chosen: {chosen}"
            print(manual_log)
            if manual_merge_dict is not None:
                manual_merge_dict[candidate_key] = chosen
            return chosen
        except Exception as e:
            print("Invalid selection. Defaulting to the shortest candidate.")
            default_choice = candidates_sorted[0]
            default_log = f"Invalid manual selection for [{candidate_key}]; defaulted to: {default_choice}"
            if manual_merge_dict is not None:
                manual_merge_dict[candidate_key] = default_choice
            return default_choice

def write_output(merged: Dict, output_fasta: str, wrap: int = 10000) -> None:
    """
    Write the merged unique sequences into the output FASTA file.
    """
    with open(output_fasta, "w") as f:
        for (seq, species_code), header in merged.items():
            f.write(f">{header}\n")
            for i in range(0, len(seq), wrap):
                f.write(seq[i:i+wrap] + "\n")

def write_log(log_entries: List[str], log_file: str) -> None:
    """
    Write the duplicate merge log entries into a log file.
    """
    with open(log_file, "w") as f:
        for entry in log_entries:
            f.write(entry + "\n\n")

def parse_merge_log(log_file: str) -> Dict[str, str]:
    """
    Parse a merge log file (human-readable) and return a manual_merge_dict
    mapping candidate_key ("|"-joined sorted headers) to chosen header.
    """
    manual = {}
    with open(log_file, "r") as f:
        entry_lines = []
        for line in f:
            line = line.rstrip("\n")
            if line == "":
                # process block
                choices = None
                chosen = None
                for l in entry_lines:
                    if l.strip().startswith("Choices:"):
                        choices = [h.strip() for h in l.split("Choices:")[1].split(",")]
                    if l.strip().startswith("Chosen:"):
                        chosen = l.split("Chosen:")[1].strip()
                if choices and chosen:
                    # Sort choices to match choose_best_header
                    sorted_choices = sort_headers(choices)
                    key = "|".join(sorted_choices)
                    manual[key] = chosen
                entry_lines = []
            else:
                entry_lines.append(line)
        # process last block if no trailing blank line
        if entry_lines:
            choices = None
            chosen = None
            for l in entry_lines:
                if l.strip().startswith("Choices:"):
                    choices = [h.strip() for h in l.split("Choices:")[1].split(",")]
                if l.strip().startswith("Chosen:"):
                    chosen = l.split("Chosen:")[1].strip()
            if choices and chosen:
                # Sort choices to match choose_best_header
                sorted_choices = sort_headers(choices)
                key = "|".join(sorted_choices)
                manual[key] = chosen
    return manual

def process_lines(lines: List[str], manual_merge_dict: Dict[str, str] = None):
    header_mapping = {}  # mapping from original header to chosen header
    seq_dict = defaultdict(lambda: defaultdict(list))
    
    for line in lines:
        parts = line.split("\t")
        if len(parts) < 2:
            continue
        header, sequence = parts[0], parts[1]
        species_code = header[:4]  # assumes species code is first 4 characters
        seq_dict[sequence][species_code].append(header)
    
    merged = {}
    log_entries = []
    header_mapping = {}
    for seq, species_groups in seq_dict.items():
        for species_code, headers in species_groups.items():
            if len(headers) > 1:
                chosen = choose_best_header(headers, manual_merge_dict)
                # Build a log entry with lines for sorted header choices and the chosen header
                sorted_choices = sort_headers(headers)
                log_entry = (
                    f"Sequence: {seq}\n"
                    f"  Species group ({species_code}) duplicates:\n"
                    f"    Choices: {', '.join(sorted_choices)}\n"
                    f"    Chosen: {chosen}"
                )
                log_entries.append(log_entry)
                for h in headers:
                    header_mapping[h] = chosen
            else:
                chosen = headers[0]
                header_mapping[chosen] = chosen
            merged[(seq, species_code)] = chosen
    return merged, log_entries, header_mapping

def merge_duplicate_seqs(input_fasta: str, output_fasta: str, log_file: str, manual_merge_dict: Dict[str, str] = None) -> Dict[str, str]:
    lines = get_fasta_tab(input_fasta)
    merged, log_entries, header_mapping = process_lines(lines, manual_merge_dict)
    write_output(merged, output_fasta)
    write_log(log_entries, log_file)
    print(f"Merged FASTA file written to: {output_fasta}")
    print(f"Duplicate merge log written to: {log_file}")
    return header_mapping

# =============================================================================
# Main function to parse arguments and process the files
# =============================================================================

def main():
    parser = argparse.ArgumentParser(description="Build and update an enzyme and compound JSON database, with optional GenBank/manual sequence fetching and duplicate merging.")
    #
    parser.add_argument("--compound_file", required=True,
                        help="Path to the standardized compound TSV input file.")
    parser.add_argument("--enzyme_file", required=True,
                        help="Path to the enzyme activity TSV input file.")
    parser.add_argument("--output_file", type=str, default="enzymes.json",
                        help="Path to output JSON file for the enzyme database.")
    parser.add_argument("--output_fasta", type=str, default="sequences.fasta",
                        help="Final output FASTA file for fetched, manual, and/or merged sequences.")
    parser.add_argument("--person", required=True,
                        help="The person who is running this code. Initials or name.")
    # Arguments for fetching sequences from GenBank
    parser.add_argument("--fetch_seqs", action="store_true",
                        help="Fetch sequences using GenBank accessions from enzyme data (GENBANK_PROT field).")
    parser.add_argument("--ncbi_email", type=str, default="",
                        help="Email for NCBI Entrez (required if --fetch_seqs is used).")
    parser.add_argument("--seq_db", type=str, default="protein",
                        help="NCBI database to query (default: protein) for sequence fetching.")
    # Arguments for integrating manually gathered sequences
    parser.add_argument("--manual_fasta", type=str, default="",
                        help="Path to manually constructed FASTA file for enzymes with manual_seq True.")
    # Arguments for merging duplicate sequences and logging naming convention choices
    parser.add_argument("--merge_seqs", action="store_true",
                        help="Merge duplicate sequences in the output FASTA file using seqkit.")
    parser.add_argument("--merge_log", type=str, default="merge.log",
                        help="Log file for duplicate merge process.")
    args = parser.parse_args()

    # --- Load previous merge choices from the human-readable merge log ---
    manual_merge_dict = {}
    if args.merge_seqs and os.path.exists(args.merge_log):
        manual_merge_dict = parse_merge_log(args.merge_log)
        print(f"Loaded merge choices from {args.merge_log}")

    # --- Build the database ---
    enzyme_registry: Dict[str, Enzyme] = {}
    compound_registry: Dict[str, Compound] = {}
    name_lookup: Dict[str, Compound] = {}
    nonmatch_logs: Dict[str, Set[str]] = {
        "SUBSTRATE": set(),
        "DONOR": set(),
        "ACCEPTOR": set(),
        "PRODUCT": set()
    }

    print("Importing compound file...")
    comp_reg, name_lookup = import_substrate_file(args.compound_file)
    compound_registry.update(comp_reg)
    print(f"Imported {len(compound_registry)} substrate compounds.")

    print("Processing enzyme activity file...")
    try:
        with open(args.enzyme_file, newline="", encoding="utf-8-sig", errors="replace") as tsvfile:
            reader = csv.DictReader(tsvfile, delimiter="\t")
            for record in reader:
                ingest_enzyme_record(record, enzyme_registry, compound_registry, name_lookup, nonmatch_logs)
    except Exception as e:
        print(f"Error reading enzyme file {args.enzyme_file}: {e}")
        sys.exit(1)
    print(f"Processed {len(enzyme_registry)} enzyme records.")

    for col in ["SUBSTRATE", "DONOR", "ACCEPTOR", "PRODUCT"]:
        if nonmatch_logs[col]:
            print(f"Non-matches for {col} column:")
            for nm in sorted(nonmatch_logs[col]):
                print(f" - {nm}")

    # --- Sequence Processing ---
    # Always write to the final FASTA file specified by --output_fasta
    # 1. Initialize/clear the final FASTA
    with open(args.output_fasta, "w") as f:
        pass

    # 2. Fetch sequences (if requested)
    if args.fetch_seqs:
        if not args.ncbi_email:
            sys.exit("Error: --ncbi_email is required when using --fetch_seqs")
        fetch_sequences_for_enzymes(enzyme_registry, args.output_fasta, args.ncbi_email, args.seq_db)

    # 3. Append manual sequences (if provided)
    if args.manual_fasta:
        try:
            with open(args.manual_fasta, "r", encoding="utf-8", errors="replace") as mf, \
                 open(args.output_fasta, "a") as out:
                out.write(mf.read())
        except FileNotFoundError:
            print(f"Warning: manual FASTA file {args.manual_fasta} not found.")

    # 4. Merge duplicate sequences in-place (if requested)
    if args.merge_seqs:
        header_mapping = merge_duplicate_seqs(
            args.output_fasta, args.output_fasta, args.merge_log, manual_merge_dict
        )
        update_fasta_ids(enzyme_registry, header_mapping)

    # --- Export updated JSON database ---
    export_data(enzyme_registry, compound_registry, args.output_file)

    # Add process metadata for build step
    try:
        with open(args.output_file, 'r') as jf:
            db = json.load(jf)
        db.setdefault('processes_run', {})['build_database'] = {
            'time': datetime.now().isoformat(),
            'person': args.person,
            'input': [
                ('compound_file', args.compound_file),
                ('enzyme_file', args.enzyme_file)
            ],
            'output': [
                ('output_file', args.output_file),
                ('output_fasta', args.output_fasta)
            ]
        }
        with open(args.output_file, 'w') as jf:
            json.dump(db, jf, indent=2)
    except Exception as e:
        print(f"Warning: failed to write process metadata: {e}")

if __name__ == "__main__":
    main()
