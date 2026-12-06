"""Copernicus Marine point extraction at haul (lat, lon, date, depth).

Bottom fields are taken at the haul's recorded depth, not a fixed level.
Never download regional cubes — one subset per haul-month, cached.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import sys
from pathlib import Path

import yaml

ROOT = Path(__file__).resolve().parents[2]
DEFAULT_CONFIG = ROOT / "config" / "sources.yaml"
CACHE = ROOT / "data" / "raw" / "cmems"

# One real SP-NORTH 2019 Q4 haul from Gate 2 inspect (smoke only).
SMOKE_HAUL = {
    "survey": "SP-NORTH",
    "year": 2019,
    "quarter": 4,
    "lat": 42.078,
    "lon": -8.9882,
    "depth_m": 105.0,
    "date": "2019-09-15",
}


def load_config(path: Path = DEFAULT_CONFIG) -> dict:
    return yaml.safe_load(path.read_text())


def cache_key(dataset: str, variable: str, lon: float, lat: float,
              depth_m: float, date: str) -> str:
    payload = json.dumps(
        {"dataset": dataset, "variable": variable, "lon": lon, "lat": lat,
         "depth_m": depth_m, "date": date},
        sort_keys=True,
    )
    return hashlib.sha256(payload.encode()).hexdigest()[:20]


def credentials_ok() -> bool:
    try:
        import copernicusmarine  # noqa: F401
    except ImportError:
        return False
    conf = Path.home() / ".copernicusmarine"
    return conf.exists() or bool(
        __import__("os").environ.get("COPERNICUSMARINE_SERVICE_USERNAME")
    )


def extract_bottom_point(
    *,
    dataset: str,
    variable: str,
    lon: float,
    lat: float,
    depth_m: float,
    date: str,
    cache_dir: Path = CACHE,
) -> dict:
    """Subset a single cell. Returns value, match offsets, cache path.

    Bottom = deepest level in [0, depth_m]. Spatial/temporal offset is
    recorded so poor matches can be flagged (Phase 2 brief).
    """
    cache_dir.mkdir(parents=True, exist_ok=True)
    key = cache_key(dataset, variable, lon, lat, depth_m, date)
    out = cache_dir / f"{variable}_{key}.json"
    if out.exists():
        return json.loads(out.read_text())

    import copernicusmarine

    ds = copernicusmarine.open_dataset(
        dataset_id=dataset,
        variables=[variable],
        minimum_longitude=lon,
        maximum_longitude=lon,
        minimum_latitude=lat,
        maximum_latitude=lat,
        start_datetime=date,
        end_datetime=date,
        minimum_depth=0,
        maximum_depth=float(depth_m),
    )
    da = ds[variable].squeeze(drop=True)
    if "depth" in da.dims:
        da = da.isel(depth=-1)  # nearest at or below haul depth (top-down grid)
    value = float(da.values)
    record = {
        "variable": variable,
        "value": value,
        "haul_lon": lon,
        "haul_lat": lat,
        "haul_depth_m": depth_m,
        "haul_date": date,
        "dataset": dataset,
        "grid_lon": float(ds.longitude.values.flat[0]) if "longitude" in ds.coords else None,
        "grid_lat": float(ds.latitude.values.flat[0]) if "latitude" in ds.coords else None,
        "grid_depth_m": float(ds.depth.values.flat[-1]) if "depth" in ds.coords else None,
        "extracted_at": "bottom",
    }
    if record["grid_lon"] is not None:
        record["offset_deg"] = (
            (record["grid_lon"] - lon) ** 2 + (record["grid_lat"] - lat) ** 2
        ) ** 0.5
    out.write_text(json.dumps(record, indent=2))
    return record


def smoke(config: dict | None = None) -> list[dict]:
    """One haul, one month, bottom thetao / so / o2. No regional cube."""
    cfg = config or load_config()
    haul = SMOKE_HAUL
    jobs = [
        (cfg["cmems"]["physics"]["dataset"], "thetao"),
        (cfg["cmems"]["physics"]["dataset"], "so"),
        (cfg["cmems"]["biogeochemistry"]["dataset"], "o2"),
    ]
    rows = []
    for dataset, var in jobs:
        rows.append(extract_bottom_point(
            dataset=dataset, variable=var,
            lon=haul["lon"], lat=haul["lat"],
            depth_m=haul["depth_m"], date=haul["date"],
        ))
    return rows


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--smoke", action="store_true",
                   help="one SP-NORTH 2019 haul, bottom thetao/so/o2")
    args = p.parse_args()
    if not args.smoke:
        p.print_help()
        sys.exit(0)
    if not credentials_ok():
        print("Copernicus credentials missing.", file=sys.stderr)
        print("  pip install copernicusmarine", file=sys.stderr)
        print("  copernicusmarine login", file=sys.stderr)
        print("Register at https://marine.copernicus.eu (free, immediate).",
              file=sys.stderr)
        sys.exit(2)
    for row in smoke():
        print(f"{row['variable']:6}  {row['value']:.4g}  "
              f"grid_z={row.get('grid_depth_m')}  "
              f"offset_deg={row.get('offset_deg')}")


if __name__ == "__main__":
    main()
