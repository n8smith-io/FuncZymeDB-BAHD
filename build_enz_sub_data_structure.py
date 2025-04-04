#!/usr/bin/env python3
"""
Build Enzyme-Reaction Data Structure and Update JSON Database

This script ingests two input files:
  1. A standardized substrate TSV file containing compound information.
     The compound name field contains a preferred name and alternative names
     separated by " ; ".
  2. An enzyme activity/reaction TSV file (e.g. BAHDv5.tsv) with enzyme-level
     activity data and reaction participants (substrate, donor, acceptor, product).

The script creates/updates a JSON file that serves as a static database
of enzymes, reactions, and compounds. The classes are designed so that the
source INDEX from the original TSV is stored in each object for traceability.

Usage example:
    python build_data.py --substrate_file substrates.tsv --enzyme_file BAHDv5.tsv --output_file enzyme_data.json
"""

import argparse
import csv
import json
import sys
from typing import Dict, Set, Optional, List, Tuple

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
                 substrate_type: str = NA,
                 compound_notes: str = NA, verified_by: str = NA,
                 source_indexes: Optional[Set[str]] = None,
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
        # Set role flags based on substrate_type (case-insensitive)
        self.is_donor = substrate_type.strip().lower() == "donor"
        self.is_acceptor = substrate_type.strip().lower() == "acceptor"
        self.compound_notes = compound_notes
        self.verified_by = verified_by
        self.source_indexes = source_indexes if source_indexes else set()
        self.classification = classification if classification else {}

    def add_alternative_names(self, names: Set[str]):
        """Add new alternative names."""
        self.alternative_names.update(names)
    
    def add_source_index(self, index: str):
        """Add a source INDEX (from the original data) to the set."""
        if index and index != NA:
            self.source_indexes.add(index)
    
    def update_role(self, substrate_type: str):
        """Update role flags (donor/acceptor) based on substrate_type string."""
        stype = substrate_type.strip().lower()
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
            "compound_notes": self.compound_notes,
            "verified_by": self.verified_by,
            "source_indexes": list(self.source_indexes),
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
    <ENZYME_COMMON_NAME>_<GENBANK_PROT> (or using UNIPROT_ID/ALT_ID as fallbacks). The original row
    INDEX values are stored in rows_index for traceability.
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
                "rows_index": {initial_row_index}
            })
        self.sequence_ids = sequence_ids if sequence_ids else {}
        self.additional_metadata = additional_metadata if additional_metadata else {}
        self.rows_index: Set[str] = {initial_row_index}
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

    def add_reaction(self, reaction: "Reaction"):
        """Add a Reaction to this enzyme and update associated compounds."""
        self.reactions.add(reaction)
        self.rows_index.add(reaction.rows_index)  # Use rows_index here instead of reaction.index
        for comp in reaction.get_participant_compounds():
            self.associated_compounds.add(comp)

    def to_dict(self) -> Dict:
        """Return a dictionary representation for JSON export."""
        return {
            "enzyme_id": self.enzyme_id,
            "common_name": self.common_name,
            "full_name": self.full_name,
            "organism": self.organism,
            "citations": [ {**cit, "rows_index": list(cit["rows_index"])} for cit in self.citations ],
            "sequence_ids": self.sequence_ids,
            "additional_metadata": self.additional_metadata,
            "rows_index": list(self.rows_index),
            "reactions": [rxn.rows_index for rxn in self.reactions],
            "associated_compounds": [comp.canonical_name for comp in self.associated_compounds],
            "manual_seq": self.manual_seq
        }

class Reaction:
    """
    Represents a reaction catalyzed by an enzyme. The original row INDEX is stored in rows_index.
    """
    def __init__(self, rows_index: str, enzyme: Enzyme,
                 substrates: Optional[Set[Compound]] = None,
                 donors: Optional[Set[Compound]] = None,
                 acceptors: Optional[Set[Compound]] = None,
                 products: Optional[Set[Compound]] = None,
                 reaction_metadata: Optional[Dict[str, str]] = None,
                 rhea_id: str = NA,
                 reaction_specific_id: str = NA):
        self.rows_index = rows_index  # Unique row index from the source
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
            "reaction_index": self.rows_index,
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
        return hash(self.rows_index)

    def __eq__(self, other):
        if not isinstance(other, Reaction):
            return False
        return self.rows_index == other.rows_index

# =============================================================================
# Utility functions for parsing and ingesting data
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
    # If empty or "NA", return a single compound with NA values.
    if compound_str.strip() == "" or compound_str.strip().upper() == NA:
        compounds.add(Compound(NA))
        return compounds

    # Split compounds using " ; " as the separator.
    for comp_part in compound_str.split(";"):
        parts = [p.strip() for p in comp_part.split("|")]
        if len(parts) != 4:
            # Optionally log or warn about a malformed compound string.
            continue
        name = parts[0] if parts[0] else NA
        pubchem = parts[1].replace("CID:", "").strip() if "CID:" in parts[1] else NA
        inchi_key = parts[2] if parts[2] else NA
        chebi = parts[3].replace("CHEBI:", "").strip() if "CHEBI:" in parts[3] else NA
        compound = Compound(canonical_name=name,
                            inchi_key=inchi_key,
                            pubchem_id=pubchem,
                            chebi_id=chebi)
        compound.add_source_index(index)
        if role:
            compound.update_role(role)
        compounds.add(compound)
    return compounds

def import_substrate_file(filename: str) -> Tuple[Dict[str, Compound], Dict[str, Compound]]:
    """
    Reads the standardized substrate TSV file and returns:
      - compound_registry: Dictionary of Compound objects keyed by their canonical name.
      - name_lookup: Dictionary mapping lower-case names (canonical and alternatives) to the Compound.
    Assumes that the substrate file has at least a "COMPOUND_NAME" field and other fields
    like INCHIKEY, CID, CHEBI, SMILES, AROMATIC, ALIPHATIC, SUBSTRATE_TYPE, etc.
    """
    compound_registry: Dict[str, Compound] = {}
    name_lookup: Dict[str, Compound] = {}

    try:
        with open(filename, newline="", encoding="utf-8-sig", errors="replace") as tsvfile:
            reader = csv.DictReader(tsvfile, delimiter="\t")
            for row in reader:
                # Split compound name field by " ; " to get preferred and alternative names.
                # Here, the first token (after trimming) is used as canonical.
                names_list = [name.strip() for name in row["COMPOUND_NAME"].split(";") if name.strip()]
                if not names_list:
                    continue  # Log warning if needed.
                canonical = names_list[0]
                alternative_names = set(names_list)
                # Convert AROMATIC and ALIPHATIC to booleans (assuming "1" means True).
                aromatic = row.get("AROMATIC", "0").strip() == "1"
                aliphatic = row.get("ALIPHATIC", "0").strip() == "1"
                substrate_type = row.get("SUBSTRATE_TYPE", NA)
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
                    substrate_type=substrate_type,
                    compound_notes=row.get("COMPOUND_NOTES", NA).strip(),
                    verified_by=row.get("VERIFIED_BY", NA).strip(),
                    source_indexes={row.get("ROW_ID", NA)}
                )
                key_lower = canonical.lower()
                if key_lower in name_lookup:
                    existing_comp = name_lookup[key_lower]
                    #existing_comp.add_alternative_names(names)
                    existing_comp.add_source_index(row.get("ROW_ID", NA))
                    existing_comp.update_role(substrate_type)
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
    rows_index = record.get("INDEX", NA)  # Original row index
    common_name = record.get("ENZYME_COMMON_NAME", NA)
    full_name = record.get("ENZYME_FULL_NAME", NA)
    organism = record.get("SPECIES", NA)

    citation = {
        "DOI": record.get("DOI", NA),
        "TITLE": record.get("TITLE", NA),
        "PMID": record.get("PMID", NA)
    }

    # Compute sequence IDs and additional metadata BEFORE using unique_id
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
        "PFAM_BAHD": record.get("PFAM_BAHD", NA),
        "EC_NUMBER": record.get("EC_NUMBER", NA)
    }

    # Extract manual_seq? and convert to boolean (e.g., "1", "true", "yes" → True)
    manual_seq = record.get("manual_seq?", NA).strip().lower() in {"1", "true", "yes"}

    # Compute unique enzyme id using priority...
    if sequence_ids.get("GENBANK_PROT", NA) != NA:
        unique_id = f"{common_name}_{sequence_ids.get('GENBANK_PROT')}"
    elif sequence_ids.get("UNIPROT_ID", NA) != NA:
        unique_id = f"{common_name}_{sequence_ids.get('UNIPROT_ID')}"
    elif sequence_ids.get("ALT_ID", NA) != NA:
        unique_id = f"{common_name}_{sequence_ids.get('ALT_ID')}"
    else:
        unique_id = f"{common_name}_NA"

    if unique_id in enzyme_registry:
        enzyme = enzyme_registry[unique_id]
        enzyme.rows_index.add(rows_index)
        # Update citations as before...
        updated = False
        for cit in enzyme.citations:
            if cit["DOI"] == citation["DOI"] and cit["TITLE"] == citation["TITLE"] and cit["PMID"] == citation["PMID"]:
                cit["rows_index"].add(rows_index)
                updated = True
                break
        if not updated and citation.get("DOI", NA) != NA:
            enzyme.citations.append({
                "DOI": citation.get("DOI", NA),
                "TITLE": citation.get("TITLE", NA),
                "PMID": citation.get("PMID", NA),
                "rows_index": {rows_index}
            })
    else:
        enzyme = Enzyme(common_name, full_name, organism,
                        citation, sequence_ids, additional_metadata,
                        initial_row_index=rows_index,
                        manual_seq=manual_seq)
        enzyme_registry[unique_id] = enzyme

    # Extract RHEA_ID for the reaction:
    rhea_id = record.get("RHEA_ID", NA)

    # Helper to match compounds and log non-matches separately by column name.
    def match_and_update(compounds: Set[Compound], col_name: str) -> Set[Compound]:
        matched = set()
        for comp in compounds:
            key = comp.canonical_name.lower()
            if key in name_lookup:
                substrate_comp = name_lookup[key]
                substrate_comp.add_source_index(rows_index)
                if comp.is_donor:
                    substrate_comp.is_donor = True
                if comp.is_acceptor:
                    substrate_comp.is_acceptor = True
                matched.add(substrate_comp)
            else:
                nonmatch_logs[col_name].add(comp.canonical_name)
                matched.add(comp)
                compound_registry[comp.canonical_name] = comp
                name_lookup[comp.canonical_name.lower()] = comp
        return matched

    substrates = match_and_update(parse_compound_str(record.get("SUBSTRATE", NA), index=rows_index), "SUBSTRATE")
    donors = match_and_update(parse_compound_str(record.get("DONOR", NA), role="donor", index=rows_index), "DONOR")
    acceptors = match_and_update(parse_compound_str(record.get("ACCEPTOR", NA), role="acceptor", index=rows_index), "ACCEPTOR")
    products = match_and_update(parse_compound_str(record.get("PRODUCT", NA), index=rows_index), "PRODUCT")

    # After matching compounds (substrates, donors, acceptors, products), compute the reaction-specific ID:
    all_compounds = substrates.union(donors, acceptors, products)
    sorted_names = sorted(comp.canonical_name for comp in all_compounds if comp.canonical_name != NA)
    reaction_specific_id = "_+_".join(sorted_names) if sorted_names else NA
    reaction_metadata = {"row_index": rows_index}

    # Then, when creating the Reaction object, pass the new values:
    reaction = Reaction(
        rows_index, 
        enzyme,
        substrates=substrates,
        donors=donors,
        acceptors=acceptors,
        products=products,
        reaction_metadata=reaction_metadata,
        rhea_id=rhea_id,
        reaction_specific_id=reaction_specific_id
    )

def export_data(enzyme_registry: Dict[str, Enzyme],
                compound_registry: Dict[str, Compound],
                filename: str):
    """
    Exports the enzyme, compound, and reaction registries to a JSON file.
    Reactions are aggregated from each enzyme's reaction set and stored as a dictionary
    keyed by the reaction's rows_index.
    """
    # Aggregate full reaction details from all enzymes in a dictionary
    reactions = {}
    for enzyme in enzyme_registry.values():
        for rxn in enzyme.reactions:
            # Use rows_index as unique key for each reaction
            reactions[rxn.rows_index] = rxn.to_dict()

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

# =============================================================================
# Main function to parse arguments and process the files
# =============================================================================

def main():
    parser = argparse.ArgumentParser(description="Build and update the enzyme reaction JSON database.")
    parser.add_argument("--substrate_file", required=True,
                        help="Path to the standardized substrate TSV file.")
    parser.add_argument("--enzyme_file", required=True,
                        help="Path to the enzyme activity/reaction TSV file (e.g., BAHDv5.tsv).")
    parser.add_argument("--output_file", required=True,
                        help="Path to output JSON file for the updated database.")

    args = parser.parse_args()

    # Registries to hold our objects.
    enzyme_registry: Dict[str, Enzyme] = {}
    compound_registry: Dict[str, Compound] = {}
    # A lookup dictionary for compounds using lower-case names.
    name_lookup: Dict[str, Compound] = {}
    # A set to log any compound names from the enzyme file that were not found in the substrate file.
    nonmatch_logs: Dict[str, Set[str]] = {
        "SUBSTRATE": set(),
        "DONOR": set(),
        "ACCEPTOR": set(),
        "PRODUCT": set()
    }

    print("Importing substrate file...")
    # Ingest the substrate file and populate compound_registry and name_lookup.
    comp_reg, name_lookup = import_substrate_file(args.substrate_file)
    compound_registry.update(comp_reg)
    print(f"Imported {len(compound_registry)} substrate compounds.")

    print("Processing enzyme activity/reaction file...")
    try:
        with open(args.enzyme_file, newline="", encoding="utf-8-sig", errors="replace") as tsvfile:
            reader = csv.DictReader(tsvfile, delimiter="\t")
            for record in reader:
                ingest_enzyme_record(record, enzyme_registry, compound_registry, name_lookup, nonmatch_logs)
    except Exception as e:
        print(f"Error reading enzyme file {args.enzyme_file}: {e}")
        sys.exit(1)
    print(f"Processed {len(enzyme_registry)} enzyme records.")

    # Log non-matches, if any.
    for col in ["SUBSTRATE", "DONOR", "ACCEPTOR", "PRODUCT"]:
        if nonmatch_logs[col]:
            print(f"Non-matches for {col} column:")
            for nm in sorted(nonmatch_logs[col]):
                print(f" - {nm}")

    # Export the updated data to a JSON file.
    export_data(enzyme_registry, compound_registry, args.output_file)

if __name__ == "__main__":
    main()
