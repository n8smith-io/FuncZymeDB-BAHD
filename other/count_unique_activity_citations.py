#!/usr/bin/env python3
import json
import argparse
from collections import defaultdict

def load_bahd(json_path):
    with open(json_path) as f:
        data = json.load(f)
    return data["compounds"], data["enzymes"], data["reactions"]

def main():
    p = argparse.ArgumentParser(
        description="Generate TSV of activities by with count of unique enzyme catalysis citations"
    )
    p.add_argument("--json", "-j", required=True,
                   help="Path to json enzyme database")
    p.add_argument("--out", "-o", default="unique_activity_citations.tsv",
                   help="Output TSV file")
    args = p.parse_args()

    compounds, enzymes, reactions = load_bahd(args.json)

    pair_stats = defaultdict(lambda: {"enzymes": set(), "dois": set()})

    for enz_id, enz_obj in enzymes.items():
        for cit in enz_obj.get("citations", []):
            doi = cit.get("DOI")
            if not doi or doi.strip() == "" or doi == "NA":
                continue
            for rxn_idx in cit.get("row_index", []):
                rxn = reactions.get(rxn_idx)
                if not rxn:
                    continue

                # lookup all acceptor canonical names
                acc_names = []
                for a in rxn.get("acceptors", []):
                    comp = compounds.get(a)
                    name = comp["canonical_name"] if comp else None
                    if name and name.strip() and name != "NA":
                        acc_names.append(name)
                # likewise donors
                don_names = []
                for d in rxn.get("donors", []):
                    comp = compounds.get(d)
                    name = comp["canonical_name"] if comp else None
                    if name and name.strip() and name != "NA":
                        don_names.append(name)

                # skip if either side is missing or had only invalid names
                if not acc_names or not don_names:
                    continue

                acc_key = "|".join(sorted(acc_names))
                don_key = "|".join(sorted(don_names))

                pair_stats[(acc_key, don_key)]["enzymes"].add(enz_id)
                pair_stats[(acc_key, don_key)]["dois"].add(doi)

    with open(args.out, "w") as out:
        out.write("enzymes\tacceptor\tdonor\tunique_assay_count\n")
        for (acc, don), stats in sorted(pair_stats.items()):
            enz_list = "|".join(sorted(stats["enzymes"]))
            count    = len(stats["dois"])
            out.write(f"{enz_list}\t{acc}\t{don}\t{count}\n")

    print(f"→ Wrote {len(pair_stats)} rows to {args.out}")

if __name__ == "__main__":
    main()
