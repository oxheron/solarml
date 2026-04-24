from __future__ import annotations

from pathlib import Path

import geopandas as gpd
from shapely.geometry import box

from solarml.config import AppConfig


def bbox_polygon_wgs84(cfg: AppConfig) -> gpd.GeoDataFrame:
    minx, miny, maxx, maxy = cfg.bbox
    poly = box(minx, miny, maxx, maxy)
    gdf = gpd.GeoDataFrame({"id": [1], "geometry": [poly]}, crs=cfg.crs_stored)
    return gdf


def write_study_region(cfg: AppConfig) -> Path:
    out = Path(cfg.paths.study_region)
    out.parent.mkdir(parents=True, exist_ok=True)
    gdf = bbox_polygon_wgs84(cfg)
    gdf.to_file(out, driver="GeoJSON")
    return out


def read_study_region(path: str | Path, crs: str = "EPSG:4326") -> gpd.GeoDataFrame:
    p = Path(path)
    gdf = gpd.read_file(p)
    if gdf.crs is None:
        gdf = gdf.set_crs(crs)
    return gdf
