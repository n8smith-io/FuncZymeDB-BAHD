#!/usr/bin/env python3
import json
import sys

def main():
    if len(sys.argv) != 2:
        print("Usage: python count_associations_with_sequences.py <json_database_file>")
        sys.exit(1)

    json_file = sys.argv[1]
    with open(json_file, "r") as f:
        data = json.load(f)
    
    enzymes = data.get("enzymes", {})
    reactions = data.get("reactions", {})

    # Count enzymes with sequences (fasta_id not equal to "NA")
    enzyme_with_seq_count = sum(1 for enzyme in enzymes.values() if enzyme.get("fasta_id", "NA") != "NA")
    
    # Build a set of enzyme IDs that have sequences.
    enzymes_with_seq = { enzyme["enzyme_id"] for enzyme in enzymes.values() if enzyme.get("fasta_id", "NA") != "NA" }
    
    # Count donor and acceptor associations only for reactions catalyzed by enzymes with sequences.
    donor_associations = 0
    acceptor_associations = 0
    for rxn in reactions.values():
        # Check if the reaction's enzyme is one that has a sequence.
        if rxn.get("enzyme_id") in enzymes_with_seq:
            donor_associations += len(rxn.get("donors", []))
            acceptor_associations += len(rxn.get("acceptors", []))

    print("Number of enzymes with sequences:", enzyme_with_seq_count)
    print("Total donor associations (enzymes with sequences):", donor_associations)
    print("Total acceptor associations (enzymes with sequences):", acceptor_associations)

if __name__ == "__main__":
    main()
