"""SHA-256 manifest of every file under data/raw/ (thesis Appendix E).

Re-running it on unchanged data gives the same file; any edited or re-pulled
raw file shows up as a changed hash. The DATRAS XML cache from Gates 1-3
(feasibility/cache) is listed too, since the haul table is built from it.

    PYTHONPATH=src python -m matching.manifest
"""

from __future__ import annotations

import hashlib
from datetime import datetime, timezone
from pathlib import Path

import pandas as pd

ROOT = Path(__file__).resolve().parents[2]
TREES = [ROOT / "data" / "raw", ROOT / "feasibility" / "cache"]
OUT = ROOT / "data" / "MANIFEST.csv"

SOURCE = {
    "cmems": "Copernicus Marine IBI reanalysis (v202511)",
    "gfw": "Global Fishing Watch 4Wings (public-global-fishing-effort v5.0)",
    "emodnet": "EMODnet Bathymetry DTM 2022",
    "naturalearth": "Natural Earth 10m v5",
    "cache": "ICES DATRAS web services",
    "worms": "WoRMS taxonomy (marinespecies.org REST)",
    "ices_vocab": "ICES vocabulary (litter codes)",
}


def sha256(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        for block in iter(lambda: f.read(1 << 20), b""):
            h.update(block)
    return h.hexdigest()


def main() -> None:
    rows = []
    for tree in TREES:
        for p in sorted(tree.rglob("*")):
            if not p.is_file() or p.name in {".gitkeep", ".DS_Store"}:
                continue
            rel = p.relative_to(ROOT)
            top = rel.parts[2] if rel.parts[0] == "data" else rel.parts[1]
            rows.append({
                "path": str(rel),
                "sha256": sha256(p),
                "bytes": p.stat().st_size,
                "source": SOURCE.get(top, top),
                "retrieved_utc": datetime.fromtimestamp(
                    p.stat().st_mtime, timezone.utc).strftime("%Y-%m-%d"),
            })
    m = pd.DataFrame(rows)
    m.to_csv(OUT, index=False)
    print(f"{len(m):,} files, {m.bytes.sum() / 1e6:,.0f} MB -> {OUT.relative_to(ROOT)}")
    print(m.groupby("source").agg(files=("path", "size"),
                                  mb=("bytes", lambda b: round(b.sum() / 1e6, 1))))


if __name__ == "__main__":
    main()
