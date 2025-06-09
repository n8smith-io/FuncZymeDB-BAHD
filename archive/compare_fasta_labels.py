#!/usr/bin/env python3
import argparse
import difflib
import re

NA = "NA"

def get_labels_from_fasta(filepath):
    """
    Read a FASTA file and return a list of labels.
    The label is taken as the entire header line (without the ">" symbol).
    """
    labels = []
    with open(filepath, 'r', encoding="utf-8", errors="replace") as f:
        for line in f:
            if line.startswith(">"):
                label = line[1:].strip()
                labels.append(label)
    return labels

def normalize_label(label):
    """
    Normalize the label by converting to lowercase, removing non-ascii characters,
    and stripping out punctuation (except underscores and periods) to allow fuzzy matching.
    """
    # Convert to lowercase.
    norm = label.lower()
    # Remove non-ASCII characters.
    norm = norm.encode("ascii", "ignore").decode("ascii")
    # Remove all characters except letters, digits, underscores, and periods.
    norm = re.sub(r"[^a-z0-9_.]+", "", norm)
    return norm

def fuzzy_match(label1, label2, threshold=0.95):
    """
    Return True if the fuzzy similarity (using difflib) between label1 and label2 is at least threshold.
    """
    ratio = difflib.SequenceMatcher(None, label1, label2).ratio()
    return ratio >= threshold

def main():
    parser = argparse.ArgumentParser(
        description="Compare FASTA labels between two files with fuzzy matching."
    )
    parser.add_argument("fasta1", help="Path to the first FASTA file.")
    parser.add_argument("fasta2", help="Path to the second FASTA file.")
    parser.add_argument("--log", default="compare_fasta_labels.log", help="Output log file name.")
    parser.add_argument("--threshold", type=float, default=0.95, help="Fuzzy matching threshold (0 to 1).")
    args = parser.parse_args()

    labels1 = get_labels_from_fasta(args.fasta1)
    labels2 = get_labels_from_fasta(args.fasta2)

    # Create a mapping from original label to normalized label.
    norm_labels1 = {label: normalize_label(label) for label in labels1}
    norm_labels2 = {label: normalize_label(label) for label in labels2}

    matched_pairs = []  # list of tuples (original label from file1, original label from file2)
    unique1 = set(labels1)
    unique2 = set(labels2)

    # For each label in file1, look for a match in file2.
    for l1, norm1 in norm_labels1.items():
        for l2, norm2 in norm_labels2.items():
            if fuzzy_match(norm1, norm2, args.threshold):
                matched_pairs.append((l1, l2))
                unique1.discard(l1)
                unique2.discard(l2)
                break

    # Write the report to the log file.
    with open(args.log, "w", encoding="utf-8") as logf:
        logf.write(f"FASTA file 1: {args.fasta1} has {len(labels1)} sequences.\n")
        logf.write(f"FASTA file 2: {args.fasta2} has {len(labels2)} sequences.\n\n")
        logf.write(f"Number of fuzzy matching label pairs: {len(matched_pairs)}\n")
        logf.write("Matching label pairs (file1, file2):\n")
        for pair in sorted(matched_pairs):
            logf.write(f"  {pair[0]}  <-->  {pair[1]}\n")
        logf.write("\n")
        logf.write(f"Labels unique to {args.fasta1} ({len(unique1)}):\n")
        for label in sorted(unique1):
            logf.write(f"  {label}\n")
        logf.write("\n")
        logf.write(f"Labels unique to {args.fasta2} ({len(unique2)}):\n")
        for label in sorted(unique2):
            logf.write(f"  {label}\n")
    
    print(f"Comparison report written to {args.log}")

if __name__ == "__main__":
    main()
