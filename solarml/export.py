"""Write GeoPackage and optional GeoJSON outputs."""

from __future__ import annotations

from pathlib import Path

import geopandas as gpd

from solarml.config import AppConfig


def write_outputs(gdf: gpd.GeoDataFrame, cfg: AppConfig) -> tuple[Path, Path]:
    p_gpkg = Path(cfg.paths.output_gpkg)
    p_geojson = Path(cfg.paths.output_geojson)
    p_gpkg.parent.mkdir(parents=True, exist_ok=True)
    p_geojson.parent.mkdir(parents=True, exist_ok=True)
    if p_gpkg.exists():
        p_gpkg.unlink()
    gdf.to_file(p_gpkg, driver="GPKG", layer="solar_buildings")
    gj = gdf.to_crs(4326) if gdf.crs and str(gdf.crs) != "EPSG:4326" else gdf
    if p_geojson.exists():
        p_geojson.unlink()
    try:
        gj.to_file(p_geojson, driver="GeoJSON")
    except (ValueError, OSError):
        (p_geojson.parent / f"{p_geojson.stem}_note.txt").write_text(
            "GeoJSON export skipped (too large or write error). Use the .gpkg output.\n",
            encoding="utf-8",
        )
    return p_gpkg, p_geojson
