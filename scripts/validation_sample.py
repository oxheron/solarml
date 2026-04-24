#!/usr/bin/env python3
"""
Write a random stratified sample of building_id values for manual QA
(e.g. Google Earth) and a small CSV with lat/lon for each pick.

  python scripts/validation_sample.py -c configs/default.yaml -n 100
"""
from __future__ import annotations

import argparse
from pathlib import Path

import geopandas as gpd
import pandas as pd

from solarml.config import load_config


def main() -> int:
    p = argparse.ArgumentParser(
        description="Stratified validation sample (manual QA / precision estimate)."
    )
    p.add_argument(
        "-c", "--config", type=Path, default=Path("configs/default.yaml")
    )
    p.add_argument(
        "-n", "--n", type=int, default=100, help="Total sample size (default 100)"
    )
    p.add_argument(
        "--gpkg",
        type=Path,
        default=None,
        help="Override path to solar_buildings.gpkg (else from config)",
    )
    p.add_argument(
        "-o",
        "--out-dir",
        type=Path,
        default=None,
        help="Output directory (default: <data_dir>/validation)",
    )
    args = p.parse_args()
    cfg = load_config(args.config)
    gpath = args.gpkg or Path(cfg.paths.output_gpkg)
    if not gpath.is_file():
        print(f"Missing GPKG: {gpath} — run join step first")
        return 1
    g = gpd.read_file(gpath, layer="solar_buildings")
    n = min(int(args.n), len(g))
    half = n // 2
    out_d = args.out_dir or (Path(cfg.paths.data_dir) / "validation")
    out_d = Path(out_d)
    out_d.mkdir(parents=True, exist_ok=True)
    w4326 = g.to_crs(4326) if g.crs else g

    if "has_solar" in g.columns and len(g[g["has_solar"] == True]) >= half and len(g[g["has_solar"] == False]) >= n - half:  # noqa: E712, E501
        pos = g[g["has_solar"] == True]  # noqa: E712
        neg = g[g["has_solar"] == False]  # noqa: E712
        s1 = pos.sample(n=half, random_state=42)
        s2 = neg.sample(n=n - half, random_state=42)
        sample = pd.concat([s1, s2]).sample(frac=1, random_state=1)
    else:
        sample = g.sample(n=n, random_state=42)

    c = w4326.loc[sample.index]
    df = pd.DataFrame(
        {
            "building_id": sample["building_id"] if "building_id" in sample else sample.index,
            "has_solar_pred": sample["has_solar"] if "has_solar" in sample else None,
            "lon": c.geometry.centroid.x,
            "lat": c.geometry.centroid.y,
            "manual_tp_fp": [""] * len(sample),
        }
    )
    if "has_solar_pred" in df.columns and df["has_solar_pred"].isna().all():
        del df["has_solar_pred"]
    out_csv = out_d / "sample_building_ids.csv"
    df.to_csv(out_csv, index=False)
    print("Wrote", out_csv, "(and use manual_tp_fp to record TP/FP in a spreadsheet).")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
