from __future__ import annotations

import os
from pathlib import Path
from typing import Any

import yaml
from pydantic import BaseModel, Field, field_validator


def _load_yaml(path: Path) -> dict[str, Any]:
    with open(path, encoding="utf-8") as f:
        return yaml.safe_load(f)


def load_config(path: str | Path) -> "AppConfig":
    p = Path(path).resolve()
    raw = _load_yaml(p)
    if "paths" in raw and isinstance(raw["paths"], dict):
        base = p.parent
        d = raw["paths"]
        for key in (
            "data_dir",
            "pbf_path",
            "study_region",
            "buildings_gpkg",
            "naip_dir",
            "naip_mosaic",
            "tiles_dir",
            "tiles_index",
            "detections_dir",
            "output_gpkg",
            "output_geojson",
        ):
            if key in d and d[key] is not None and not os.path.isabs(d[key]):
                d[key] = str((base / d[key]).resolve())
    return AppConfig.model_validate(raw)


class PathConfig(BaseModel):
    data_dir: str = "data"
    pbf_path: str = "data/raw/osm/california-latest.osm.pbf"
    geofabrik_url: str = (
        "https://download.geofabrik.de/north-america/us/california-latest.osm.pbf"
    )
    study_region: str = "data/raw/study_region.geojson"
    buildings_gpkg: str = "data/processed/buildings.gpkg"
    naip_dir: str = "data/raw/naip"
    naip_mosaic: str = "data/processed/naip/naip_mosaic.tif"
    tiles_dir: str = "data/processed/tiles"
    tiles_index: str = "data/processed/tiles_index.parquet"
    detections_dir: str = "data/processed/detections"
    output_gpkg: str = "data/out/solar_buildings.gpkg"
    output_geojson: str = "data/out/solar_buildings.geojson"


class NaipConfig(BaseModel):
    collection: str = "naip"
    year: int | None = None
    max_items: int = 500
    rgb_bands: list[int] = Field(default=[1, 2, 3])

    @field_validator("rgb_bands")
    @classmethod
    def _bands(cls, v: list[int]) -> list[int]:
        if len(v) != 3:
            raise ValueError("rgb_bands must be three 1-based band indices")
        return v


class TilingConfig(BaseModel):
    size: int = 512
    stride_fraction: float = 0.5
    min_intersection_with_building_m2: float = 1.0


class YoloConfig(BaseModel):
    weights: str = "yolov8n.pt"
    conf: float = 0.25
    iou: float = 0.5
    batch: int = 4
    device: str | None = None


class HasSolarConfig(BaseModel):
    min_overlap_m2: float = 3.0
    min_roof_fraction: float = 0.02


class AppConfig(BaseModel):
    model_config = {"extra": "ignore", "frozen": True}

    bbox: tuple[float, float, float, float]  # minx, miny, maxx, maxy WGS84
    crs_stored: str = "EPSG:4326"
    crs_working: str = "EPSG:32610"
    paths: PathConfig = Field(default_factory=PathConfig)
    naip: NaipConfig = Field(default_factory=NaipConfig)
    tiling: TilingConfig = Field(default_factory=TilingConfig)
    yolo: YoloConfig = Field(default_factory=YoloConfig)
    geo_nms_iou: float = 0.5
    has_solar: HasSolarConfig = Field(default_factory=HasSolarConfig)

    @field_validator("bbox", mode="before")
    @classmethod
    def _bbox(cls, v: list[float] | tuple[float, ...]) -> tuple[float, float, float, float]:
        t = tuple(float(x) for x in v)
        if len(t) != 4:
            raise ValueError("bbox must have four values: minx, miny, maxx, maxy")
        if t[0] >= t[2] or t[1] >= t[3]:
            raise ValueError("invalid bbox ordering")
        return t  # type: ignore[return-value]
