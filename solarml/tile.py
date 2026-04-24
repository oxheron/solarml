"""Cut NAIP mosaic into georeferenced image tiles and an index file."""

from __future__ import annotations

from pathlib import Path
from typing import Any

import geopandas as gpd
import numpy as np
import pandas as pd
import rasterio
import rasterio.windows
from shapely.geometry import box
from tqdm import tqdm

from solarml.config import AppConfig


def _iter_windows(
    height: int, width: int, size: int, stride: int
) -> list[tuple[int, int, rasterio.windows.Window]]:
    out: list[tuple[int, int, rasterio.windows.Window]] = []
    for row in range(0, max(1, height - size + 1), stride):
        for col in range(0, max(1, width - size + 1), stride):
            w = int(min(size, width - col))
            h = int(min(size, height - row))
            if w < 2 or h < 2:
                continue
            out.append(
                (row, col, rasterio.windows.Window(col, row, w, h))  # col_off,row_off, width, height
            )
    if not out and height >= 2 and width >= 2:
        out.append(
            (0, 0, rasterio.windows.Window(0, 0, min(size, width), min(size, height)))
        )
    return out


def _tile_hits_building(
    tile_box,
    buildings_w: gpd.GeoDataFrame,
    min_area: float,
) -> bool:
    if buildings_w.empty:
        return True
    s = gpd.clip(buildings_w, tile_box)  # type: ignore[assignment]
    if s.empty:
        return False
    return bool(s.geometry.area.sum() >= min_area)


def make_tiles(cfg: AppConfig) -> Path:
    mosaic = Path(cfg.paths.naip_mosaic)
    if not mosaic.is_file():
        raise FileNotFoundError(f"NAIP mosaic not found: {mosaic}")
    tdir = Path(cfg.paths.tiles_dir)
    tdir.mkdir(parents=True, exist_ok=True)

    buildings_w = gpd.read_file(cfg.paths.buildings_gpkg, layer="buildings")
    buildings_w = buildings_w.to_crs(cfg.crs_working)

    size = int(cfg.tiling.size)
    stride = max(1, int(size * float(cfg.tiling.stride_fraction)))
    rows_out: list[dict[str, Any]] = []
    bmin = float(cfg.tiling.min_intersection_with_building_m2)

    with rasterio.open(mosaic) as src:
        full_tr = src.transform
        w_img = int(src.width)
        h_img = int(src.height)
        crs = src.crs
        windows = _iter_windows(h_img, w_img, size, stride)
        for (tr, tc, win) in tqdm(windows, desc="Tiles"):
            t_affine = rasterio.windows.transform(win, full_tr)
            bnds = rasterio.transform.array_bounds(
                int(win.height), int(win.width), t_affine
            )
            west, south, east, north = bnds
            tpoly = gpd.GeoDataFrame(geometry=[box(west, south, east, north)], crs=crs)
            tpoly = tpoly.to_crs(cfg.crs_working)
            t_box = tpoly.geometry.iloc[0]
            if not _tile_hits_building(t_box, buildings_w, bmin):
                continue
            n_b = min(3, int(src.count))
            arr = src.read(
                list(range(1, n_b + 1)), window=win, boundless=True, fill_value=0
            )
            if arr.shape[0] < 3:
                raise ValueError("Expected 3 bands in mosaic; check NAIP build step")
            rgb = np.transpose(arr, (1, 2, 0))
            out_name = f"tile_r{tr}_c{tc}.png"
            out_path = tdir / out_name
            _write_png_bgr(out_path, rgb)
            A = t_affine
            row = {
                "tile_id": f"r{tr}_c{tc}",
                "row": tr,
                "col": tc,
                "path": str(out_path.resolve()),
                "window_col": int(win.col_off),
                "window_row": int(win.row_off),
                "width": int(win.width),
                "height": int(win.height),
                "affine_a": A.a,
                "affine_b": A.b,
                "affine_c": A.c,
                "affine_d": A.d,
                "affine_e": A.e,
                "affine_f": A.f,
            }
            row["geometry_wkt"] = t_box.wkt
            row["crs"] = str(crs)
            rows_out.append(row)

    idx = Path(cfg.paths.tiles_index)
    idx.parent.mkdir(parents=True, exist_ok=True)
    dfp = pd.DataFrame(rows_out)
    if dfp.empty:
        dfp.to_parquet(idx, index=False)
        return idx
    dfp.to_parquet(idx, index=False)
    return idx


def _write_png_bgr(path: Path, img_rgb: np.ndarray) -> None:
    import cv2  # type: ignore[import-untyped]
    bgr = np.ascontiguousarray(img_rgb[:, :, ::-1], dtype=np.uint8)
    cv2.imwrite(path.as_posix(), bgr)
