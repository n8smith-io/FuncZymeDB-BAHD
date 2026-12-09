"""Read group membership and lineage fields from the canonical orthology database."""

from pathlib import Path
from typing import Any

ORTHOLOGY_DB = Path(__file__).resolve().parents[2] / "data/orthology/BAHDv8_OG.json"
LINEAGE_DEPTH = {
    "species": -3,
    "genus": -2,
    "family": -1,
    "order": 0,
    **{f"clade{i}": i for i in range(1, 9)},
}


def lineage_metadata(og_db: dict[str, Any]) -> tuple[dict[str, str], dict[str, dict[str, Any]]]:
    sequence_to_og = {
        str(key): str(value["OG"])
        for key, value in (og_db.get("og_map") or {}).items()
        if isinstance(value, dict) and value.get("OG")
    }
    metadata: dict[str, dict[str, Any]] = {}
    for og, entry in (og_db.get("orthogroups") or {}).items():
        lineage = str(entry.get("narrowest_common_lineage") or "")
        matching = [
            level
            for level in LINEAGE_DEPTH
            if lineage and lineage in ((entry.get("lineages") or {}).get(level) or [])
        ]
        level = matching[0] if matching else ""
        depth = LINEAGE_DEPTH.get(level, -99)
        metadata[str(og)] = {
            "og_narrowest_common_lineage": lineage,
            "og_lineage_level": level,
            "og_lineage_depth": depth,
            "n_og_species": len(entry.get("species") or []),
            "n_uncharacterized_og_members": len(entry.get("unchar_enz") or []),
            "n_characterized_og_members": len(entry.get("char_enz") or []),
        }
    return sequence_to_og, metadata
