"""Global Fishing Watch apparent fishing effort over the study box.

4Wings v3 report, 0.1 deg cells (spatial-resolution LOW), monthly, grouped
by gear type, one request per year 2012..2022 (AIS effort starts 2012).
The raw JSON response per year is kept gzipped and never edited; the parsed
long table is rebuilt from it.

Token: GFW_API_TOKEN in .env. Licence CC BY-NC 4.0.

    PYTHONPATH=src python -m matching.gfw_extract
"""

from __future__ import annotations

import gzip
import json
import os
from pathlib import Path

import pandas as pd
import requests

ROOT = Path(__file__).resolve().parents[2]
RAW = ROOT / "data" / "raw" / "gfw"
OUT = ROOT / "data" / "interim" / "gfw_effort_monthly.parquet"

URL = "https://gateway.api.globalfishingwatch.org/v3/4wings/report"
DATASET = "public-global-fishing-effort:latest"
YEARS = range(2012, 2023)
# Study box with a 0.1 deg margin around the haul extent.
BOX = [[-11.5, 41.7], [-1.0, 41.7], [-1.0, 52.1], [-11.5, 52.1], [-11.5, 41.7]]


def fetch_year(year: int, token: str) -> dict:
    params = {
        "spatial-resolution": "LOW",
        "temporal-resolution": "MONTHLY",
        "group-by": "GEARTYPE",
        "datasets[0]": DATASET,
        "date-range": f"{year}-01-01,{year + 1}-01-01",
        "format": "JSON",
        "spatial-aggregation": "false",
    }
    r = requests.post(URL, params=params,
                      json={"geojson": {"type": "Polygon", "coordinates": [BOX]}},
                      headers={"Authorization": f"Bearer {token}"}, timeout=600)
    r.raise_for_status()
    j = r.json()
    if j.get("nextOffset"):
        raise RuntimeError(f"{year}: paginated response, not handled")
    return j


def parse(j: dict) -> pd.DataFrame:
    (version, rows), = j["entries"][0].items()
    df = pd.DataFrame(rows)
    df["dataset_version"] = version
    return df


def main() -> None:
    from dotenv import load_dotenv
    load_dotenv(ROOT / ".env")
    token = os.environ["GFW_API_TOKEN"]
    RAW.mkdir(parents=True, exist_ok=True)

    frames = []
    for y in YEARS:
        raw = RAW / f"effort_{y}.json.gz"
        if not raw.exists():
            raw.write_bytes(gzip.compress(json.dumps(fetch_year(y, token)).encode()))
        df = parse(json.loads(gzip.decompress(raw.read_bytes())))
        print(f"  {y}: {len(df):>7,} cell-month-gear rows, "
              f"{df.hours.sum():>10,.0f} h, {df.dataset_version.iloc[0]}")
        frames.append(df)

    eff = pd.concat(frames, ignore_index=True)
    eff = eff[eff.date.str[:4].astype(int).isin(YEARS)]
    eff.to_parquet(OUT, index=False)
    print(f"{len(eff):,} rows -> {OUT.relative_to(ROOT)}")
    print("gear types:", eff.groupby("geartype").hours.sum().sort_values(
        ascending=False).round(0).head(8).to_dict())


if __name__ == "__main__":
    main()
