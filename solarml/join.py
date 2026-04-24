"""Project detections to ground, NMS, spatial join to buildings, label has_solar."""

from __future__ import annotations

import json
from pathlib import Path

import geopandas as gpd
import pandas as pd
import rasterio
import shapely
from shapely.ops import unary_union
from tqdm import tqdm

from solarml.config import AppConfig
from solarml.georef import nms_iou, xyxy_pixels_to_ground


def _affine_from_row(r: pd.Series) -> rasterio.Affine:
    return rasterio.Affine(
        float(r["affine_a"]),
        float(r["affine_b"]),
        float(r["affine_c"]),
        float(r["affine_d"]),
        float(r["affine_e"]),
        float(r["affine_f"]),
    )


def _load_ground_detections(
    cfg: AppConfig,
) -> tuple[list, list[float], list[str]]:
    idx = Path(cfg.paths.tiles_index)
    ddir = Path(cfg.paths.detections_dir)
    df = pd.read_parquet(idx)
    if df.empty:
        return [], [], []
    polys: list = []
    confs: list[float] = []
    tids: list[str] = []
    for _, row in tqdm(df.iterrows(), total=len(df), desc="det→ground"):
        tid = str(row["tile_id"])
        p = ddir / f"{tid}.json"
        if not p.is_file():
            continue
        data = json.loads(p.read_text(encoding="utf-8"))
        A = _affine_from_row(row)
        xyx = data.get("xyxy", [])
        cfs = data.get("conf", [])
        for k, (x1, y1, x2, y2) in enumerate(xyx):
            c = cfs[k] if k < len(cfs) else 0.0
            poly = xyxy_pixels_to_ground(A, float(x1), float(y1), float(x2), float(y2))
            if not poly.is_valid or poly.is_empty or poly.area <= 0:
                continue
            polys.append(shapely.make_valid(poly))
            confs.append(float(c))
            tids.append(tid)
    if not polys:
        return [], [], []
    keep = nms_iou(polys, confs, float(cfg.geo_nms_iou))
    return (
        [polys[i] for i in keep],
        [confs[i] for i in keep],
        [tids[i] for i in keep],
    )


def run_join(cfg: AppConfig) -> gpd.GeoDataFrame:
    b = gpd.read_file(cfg.paths.buildings_gpkg, layer="buildings")
    b = b.set_crs(b.crs or cfg.crs_stored)
    b_w = b.to_crs(cfg.crs_working)

    polys, confs, _tids = _load_ground_detections(cfg)
    m = float(cfg.has_solar.min_overlap_m2)
    f = float(cfg.has_solar.min_roof_fraction)

    if not polys:
        out = b_w.copy()
        out["has_solar"] = False
        out["confidence"] = 0.0
        out["solar_area"] = 0.0
        out["detection_count"] = 0
        out["roof_area_m2"] = out.geometry.area
        return out.to_crs(cfg.crs_stored)

    d = gpd.GeoDataFrame(
        {"conf": confs, "geometry": polys},
        crs=cfg.crs_working,
    )
    out_rows: list[dict] = []
    for _, br in tqdm(b_w.iterrows(), total=len(b_w), desc="join buildings"):
        bgeom = br.geometry
        roof = float(bgeom.area)
        if d.empty:
            subs = d.head(0)
        else:
            subs = d[d.geometry.intersects(bgeom)]
        hits = [subs.iloc[i] for i in range(len(subs))]
        if not hits:
            out_rows.append(
                {
                    "building_id": br["building_id"],
                    "has_solar": False,
                    "confidence": 0.0,
                    "solar_area": 0.0,
                    "detection_count": 0,
                    "roof_area_m2": roof,
                }
            )
            continue
        inter = [bgeom.intersection(h["geometry"]) for h in hits]
        inter = [g for g in inter if g and not g.is_empty]
        u = unary_union(inter) if inter else None
        sa = float(u.area) if u and not u.is_empty else 0.0
        mconf = max(float(h["conf"]) for h in hits)
        dcnt = len(hits)
        has_sol = sa >= max(m, f * roof)
        out_rows.append(
            {
                "building_id": br["building_id"],
                "has_solar": bool(has_sol),
                "confidence": float(mconf),
                "solar_area": sa,
                "detection_count": int(dcnt),
                "roof_area_m2": roof,
            }
        )

    g = gpd.GeoDataFrame(out_rows, geometry=b_w.geometry, crs=cfg.crs_working)
    g = g.to_crs(cfg.crs_stored)
    return g
