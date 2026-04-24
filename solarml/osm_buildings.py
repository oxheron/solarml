"""Building footprints from OpenStreetMap (Overpass API; bbox extract)."""

from __future__ import annotations

import json
from importlib.metadata import PackageNotFoundError, version
from pathlib import Path

import geopandas as gpd
import pandas as pd
import requests
import shapely
from shapely.geometry import Polygon

from solarml.config import AppConfig
from solarml.region import read_study_region

OVERPASS_URL = "https://overpass-api.de/api/interpreter"

try:
    _SOLARML_VERSION = version("solarml")
except PackageNotFoundError:
    _SOLARML_VERSION = "0.1.0"
# overpass-api.de returns 406 for generic python-requests User-Agents; identify this client.
OVERPASS_HEADERS = {
    "User-Agent": f"SolarML/{_SOLARML_VERSION} (OpenStreetMap building footprints; solarml)",
}


def _ways_to_polygons(elements: list[dict]) -> list[tuple[int, Polygon]]:
    out: list[tuple[int, Polygon]] = []
    for el in elements:
        if el.get("type") != "way":
            continue
        tags = el.get("tags") or {}
        if not tags.get("building"):
            continue
        geom = el.get("geometry")
        if not geom:
            continue
        coords = [(pt["lon"], pt["lat"]) for pt in geom]
        if len(coords) < 3:
            continue
        if coords[0] != coords[-1]:
            coords = coords + [coords[0]]
        try:
            poly = Polygon(coords)
            if not poly.is_valid:
                poly = shapely.make_valid(poly)
            if poly.is_empty or poly.geom_type != "Polygon":
                continue
            out.append((int(el["id"]), poly))
        except (ValueError, TypeError, KeyError):
            continue
    return out


def fetch_buildings_overpass(cfg: AppConfig, *, url: str = OVERPASS_URL) -> gpd.GeoDataFrame:
    minx, miny, maxx, maxy = cfg.bbox
    south, west, north, east = miny, minx, maxy, maxx
    q = f"""
    [out:json][timeout:600];
    (
      way["building"]({south},{west},{north},{east});
    );
    out geom;
    """
    r = requests.post(url, data={"data": q}, headers=OVERPASS_HEADERS, timeout=650)
    r.raise_for_status()
    data = r.json()
    elems = data.get("elements") or []
    pairs = _ways_to_polygons(elems)
    if not pairs:
        return gpd.GeoDataFrame(geometry=[], crs=4326)
    ids, geoms = zip(*pairs, strict=True)
    gdf = gpd.GeoDataFrame({"osm_id": [str(i) for i in ids], "geometry": geoms}, crs=4326)
    return gdf


def _assign_building_id(gdf: gpd.GeoDataFrame) -> gpd.GeoDataFrame:
    gdf = gdf.copy()
    gdf = gdf.reset_index(drop=True)
    gdf["part"] = gdf.groupby("osm_id", sort=False).cumcount()
    gdf["building_id"] = [
        f"w{a}" if p == 0 else f"w{a}_{p}"
        for a, p in zip(gdf["osm_id"], gdf["part"], strict=True)
    ]
    return gdf.drop(columns=["part"])


def clean_and_save_buildings(cfg: AppConfig, gdf: gpd.GeoDataFrame) -> Path:
    gdf = gdf.set_crs(4326)
    study = read_study_region(cfg.paths.study_region)
    study_4326 = study.to_crs(4326)
    gdf = gdf.clip(study_4326, keep_geom_type=True)  # type: ignore[assignment]
    gdf = gdf.explode(index_parts=False)  # type: ignore[call-arg]
    gdf = gdf.reset_index(drop=True)
    gdf["geometry"] = gdf.geometry.map(shapely.make_valid)
    gdf = gdf[gdf.geometry.geom_type.isin(["Polygon", "MultiPolygon"])]
    gdf = gdf.explode(index_parts=False)  # type: ignore[call-arg]
    gdf = gdf.reset_index(drop=True)
    gdf = gdf[gdf.geometry.geom_type == "Polygon"]
    gdf = _assign_building_id(gdf)
    w = gdf.to_crs(cfg.crs_working)
    gdf["building_area_m2"] = w.geometry.area.astype("float64")
    gdf = gdf.set_crs(cfg.crs_stored)
    out = Path(cfg.paths.buildings_gpkg)
    out.parent.mkdir(parents=True, exist_ok=True)
    if out.exists():
        out.unlink()
    gdf.to_file(out, driver="GPKG", layer="buildings")
    return out


def _empty_gpkg(cfg: AppConfig) -> Path:
    gdf = gpd.GeoDataFrame(
        {
            "building_id": pd.Series([], dtype="str"),
            "osm_id": pd.Series([], dtype="str"),
            "building_area_m2": pd.Series([], dtype="float"),
        },
        geometry=gpd.GeoSeries([], dtype="geometry", crs=cfg.crs_stored),
        crs=cfg.crs_stored,
    )
    out = Path(cfg.paths.buildings_gpkg)
    out.parent.mkdir(parents=True, exist_ok=True)
    if out.exists():
        out.unlink()
    gdf.to_file(out, driver="GPKG", layer="buildings")
    return out


def run_buildings_pipeline(
    cfg: AppConfig, *, skip_pbf_download: bool = False, overpass_url: str = OVERPASS_URL
) -> Path:
    _ = skip_pbf_download
    try:
        raw = fetch_buildings_overpass(cfg, url=overpass_url)
    except (requests.RequestException, json.JSONDecodeError, OSError) as e:
        raise RuntimeError(
            f"Overpass download failed: {e}. "
            "Try a smaller bbox or a different public Overpass endpoint."
        ) from e
    if raw.empty:
        return _empty_gpkg(cfg)
    return clean_and_save_buildings(cfg, raw)
