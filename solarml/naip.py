"""NAIP via Microsoft Planetary Computer STAC; mosaic with rasterio."""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import planetary_computer
import pystac_client
import rasterio
import rasterio.transform
from rasterio.crs import CRS
from rasterio.merge import merge
from rasterio.warp import Resampling, reproject, transform_bounds
from shapely.geometry import box, mapping
from tqdm import tqdm

from solarml.config import AppConfig


def _box_geojson(cfg: AppConfig) -> dict:
    minx, miny, maxx, maxy = cfg.bbox
    return mapping(box(minx, miny, maxx, maxy))


def search_naip_items(cfg: AppConfig) -> list:
    catalog = pystac_client.Client.open(
        "https://planetarycomputer.microsoft.com/api/stac/v1",
        modifier=planetary_computer.sign_inplace,
    )
    q: dict = {
        "collections": [cfg.naip.collection],
        "intersects": _box_geojson(cfg),
        "max_items": cfg.naip.max_items,
    }
    if cfg.naip.year is not None:
        q["query"] = {"naip:year": {"eq": int(cfg.naip.year)}}
    search = catalog.search(**q)
    return list(search.items())


def _asset_href_for_image(item) -> str | None:
    for key in ("image", "cog", "data"):
        a = item.assets.get(key)
        if a and a.href:
            return a.href
    for a in item.assets.values():
        if a.media_type and "tiff" in a.media_type.lower() and a.href:
            return a.href
    for a in item.assets.values():
        if a.href and a.href.lower().endswith((".tif", ".tiff")):
            return a.href
    return None


def _open_signed(href: str) -> rasterio.DatasetReader:
    try:
        return rasterio.open(href)
    except (OSError, rasterio.RasterioIOError):
        h = str(planetary_computer.sign(href))  # type: ignore[assignment]
        return rasterio.open(h)


def _copy_item_meta(out_dir: Path, items: list) -> None:
    out_dir.mkdir(parents=True, exist_ok=True)
    meta = [
        {
            "id": it.id,
            "datetime": str(it.datetime) if it.datetime else None,
            "properties": dict(it.properties) if it.properties else {},
        }
        for it in items
    ]
    (out_dir / "stac_items.json").write_text(
        json.dumps(meta, indent=2, default=str), encoding="utf-8"
    )
    (out_dir / "rgb_bands_1based.txt").write_text(
        "NAIP 4-band COG: 1=Red, 2=Green, 3=Blue, 4=NIR. "
        "Config naip.rgb_bands selects which bands to write to the RGB mosaic (default 1,2,3).\n",
        encoding="utf-8",
    )


def _pick_year_mode(items: list) -> list:
    years = [it.properties.get("naip:year") for it in items if it]
    if not years:
        return items
    ymode = max(set(years), key=years.count)  # type: ignore[type-var]
    return [it for it in items if it.properties.get("naip:year") == ymode]


def build_mosaic(cfg: AppConfig, *, skip_if_exists: bool = True) -> Path:
    out_path = Path(cfg.paths.naip_mosaic)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    if skip_if_exists and out_path.is_file() and out_path.stat().st_size > 0:
        return out_path

    items = search_naip_items(cfg)
    if not items:
        raise RuntimeError(
            "No NAIP STAC items for this bbox/time. Widen bbox or set naip.year."
        )
    if cfg.naip.year is None:
        items = _pick_year_mode(items)
    _copy_item_meta(Path(cfg.paths.naip_dir), items)

    datasets: list[rasterio.DatasetReader] = []
    for it in tqdm(items, desc="NAIP open"):
        href = _asset_href_for_image(it)
        if not href:
            continue
        try:
            ds = _open_signed(href)
            datasets.append(ds)
        except (OSError, rasterio.RasterioIOError) as e:  # pragma: no cover
            print(f"Skip item {it.id}: {e}")

    if not datasets:
        raise RuntimeError("No readable NAIP rasters; check STAC item assets")

    nodata = 0
    m_arr, m_trans = merge(datasets, nodata=nodata)
    src_crs = datasets[0].crs
    for d in datasets:
        d.close()
    minx, miny, maxx, maxy = cfg.bbox
    dst_crs = CRS.from_string(cfg.crs_working)
    west, south, east, north = transform_bounds(
        "EPSG:4326", dst_crs, minx, miny, maxx, maxy, densify_pts=21
    )
    d_res = 1.0
    dst_w = int(np.ceil((east - west) / d_res))
    dst_h = int(np.ceil((north - south) / d_res))
    if dst_w < 2 or dst_h < 2:
        raise RuntimeError("Destination mosaic dimensions too small; check bbox / CRS")
    dst_transform = rasterio.transform.from_bounds(
        west, south, east, north, dst_w, dst_h
    )

    bidx = [b - 1 for b in cfg.naip.rgb_bands]
    out = np.zeros((len(bidx), dst_h, dst_w), dtype=m_arr.dtype)
    for di, sbi in enumerate(bidx):
        if sbi >= m_arr.shape[0]:
            raise ValueError(
                f"naip.rgb_bands references band {sbi + 1} but merged raster has {m_arr.shape[0]} bands"
            )
        reproject(
            source=m_arr[int(sbi), :, :],
            destination=out[di, :, :],
            src_transform=m_trans,
            src_crs=src_crs,
            dst_transform=dst_transform,
            dst_crs=dst_crs,
            resampling=Resampling.bilinear,
        )

    profile = {
        "driver": "GTiff",
        "width": dst_w,
        "height": dst_h,
        "count": out.shape[0],
        "dtype": out.dtype,
        "crs": dst_crs,
        "transform": dst_transform,
        "compress": "deflate",
        "tiled": True,
    }
    if out_path.exists():
        out_path.unlink()
    with rasterio.open(out_path, "w", **profile) as dst:
        for i in range(out.shape[0]):
            dst.write(out[i, :, :], i + 1)
    return out_path
