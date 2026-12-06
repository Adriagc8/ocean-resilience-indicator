"""WoRMS classification of every taxon in the catch -> data/interim/taxa.csv

Raw WoRMS responses are cached under data/raw/worms/ (immutable, hashed with
the rest of data/raw). Columns: aphia, name, rank, phylum, class, order,
family, genus, group, species_level.

`group` is the coarse grouping used to set the taxonomic scope of the
biodiversity targets: fish (Actinopteri, Elasmobranchii, Holocephali,
Myxini, Petromyzonti), cephalopod, crustacean, other invertebrate.

    PYTHONPATH=src python -m features.taxa
"""

from __future__ import annotations

import gzip
import json
import time
from pathlib import Path

import pandas as pd
import requests

ROOT = Path(__file__).resolve().parents[2]
RAW = ROOT / "data" / "raw" / "worms"
SPECIES = ROOT / "data" / "interim" / "catch_species.parquet"
OUT = ROOT / "data" / "interim" / "taxa.csv"

API = "https://www.marinespecies.org/rest/AphiaRecordsByAphiaIDs"
BATCH = 50

FISH_CLASSES = {"Actinopteri", "Actinopterygii", "Elasmobranchii",
                "Holocephali", "Myxini", "Petromyzonti", "Teleostei"}


def fetch(ids: list[int]) -> list[dict]:
    RAW.mkdir(parents=True, exist_ok=True)
    records = []
    for i in range(0, len(ids), BATCH):
        chunk = ids[i:i + BATCH]
        path = RAW / f"aphia_{chunk[0]}_{chunk[-1]}_{len(chunk)}.json.gz"
        if not path.exists():
            r = requests.get(API, params=[("aphiaids[]", a) for a in chunk],
                             timeout=60)
            r.raise_for_status()
            path.write_bytes(gzip.compress(r.content))
            time.sleep(0.5)
        records += [x for x in json.loads(gzip.decompress(path.read_bytes())) if x]
    return records


def group(row) -> str:
    if row["class"] in FISH_CLASSES:
        return "fish"
    if row["class"] == "Cephalopoda":
        return "cephalopod"
    if row["phylum"] == "Arthropoda":
        return "crustacean"
    return "other_invertebrate"


def main() -> None:
    ids = sorted(pd.read_parquet(SPECIES, columns=["aphia"]).aphia.unique().tolist())
    recs = fetch(ids)
    t = pd.DataFrame([{
        "aphia": r["AphiaID"], "name": r["scientificname"], "rank": r["rank"],
        "phylum": r.get("phylum"), "class": r.get("class"), "order": r.get("order"),
        "family": r.get("family"), "genus": r.get("genus"),
        "valid_aphia": r.get("valid_AphiaID"),
    } for r in recs]).drop_duplicates("aphia")
    t["group"] = t.apply(group, axis=1)
    t["species_level"] = t["rank"].isin(["Species", "Subspecies"])
    missing = set(ids) - set(t.aphia)
    t.sort_values("aphia").to_csv(OUT, index=False)
    print(f"{len(t)} / {len(ids)} taxa classified -> {OUT.relative_to(ROOT)}; "
          f"unresolved: {sorted(missing)}")
    print(t.groupby(["group", "species_level"]).size().unstack(fill_value=0))


if __name__ == "__main__":
    main()
