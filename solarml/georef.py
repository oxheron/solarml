"""Map pixel / image coordinates to shapely geometries in a raster CRS."""

from __future__ import annotations

import rasterio.transform
import rasterio.windows
from shapely.geometry import Polygon, box

Affine = tuple  # simplify


def window_affine(
    full_transform: rasterio.Affine, window: rasterio.windows.Window
) -> rasterio.Affine:
    return rasterio.windows.transform(window, full_transform)


def xyxy_pixels_to_ground(
    affine: rasterio.Affine, x1: float, y1: float, x2: float, y2: float
) -> Polygon:
    """Pixel xyxy in image; top-left origin. Returns an axis-aligned polygon in map coords."""
    xs, ys = rasterio.transform.xy(
        affine, [y1, y1, y2, y2], [x1, x2, x1, x2], offset="ul"
    )
    return box(float(min(xs)), float(min(ys)), float(max(xs)), float(max(ys)))


def nms_iou(
    polys: list[Polygon], scores: list[float], iou_th: float
) -> list[int]:
    """Greedy NMS by IoU; returns kept indices in original order of selection."""
    order = sorted(range(len(polys)), key=lambda i: scores[i], reverse=True)
    keep: list[int] = []
    while order:
        i = order.pop(0)
        keep.append(i)
        next_order: list[int] = []
        for j in order:
            a, b = polys[i], polys[j]
            inter = a.intersection(b).area
            u = a.area + b.area - inter
            iou = inter / u if u > 0 else 0.0
            if iou < iou_th:
                next_order.append(j)
        order = next_order
    return keep
