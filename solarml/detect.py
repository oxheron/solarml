"""Run Ultralytics YOLO on tile images; cache JSON per tile."""

from __future__ import annotations

import json
from pathlib import Path

import pandas as pd
from tqdm import tqdm
from ultralytics import YOLO

from solarml.config import AppConfig


def run_yolo(cfg: AppConfig) -> Path:
    idx = Path(cfg.paths.tiles_index)
    if not idx.is_file():
        raise FileNotFoundError(f"Tiles index not found: {idx}")
    ddir = Path(cfg.paths.detections_dir)
    ddir.mkdir(parents=True, exist_ok=True)

    df = pd.read_parquet(idx)
    if df.empty:
        (ddir / "_empty.txt").write_text("no tiles", encoding="utf-8")
        return ddir

    model = YOLO(cfg.yolo.weights)
    dev = cfg.yolo.device
    batch = max(1, int(cfg.yolo.batch))
    conf = float(cfg.yolo.conf)
    iou = float(cfg.yolo.iou)

    paths = df["path"].tolist()
    tids = df["tile_id"].astype(str).tolist()
    results = model.predict(
        source=paths,
        conf=conf,
        iou=iou,
        device=dev,
        batch=batch,
        verbose=False,
    )
    for r, tid in tqdm(
        list(zip(results, tids, strict=True)), desc="YOLO save", total=len(tids)
    ):
        out = ddir / f"{tid}.json"
        if r.boxes is None or len(r.boxes) == 0:
            out.write_text(
                json.dumps({"tile_id": tid, "xyxy": [], "conf": [], "cls": []}),
                encoding="utf-8",
            )
            continue
        xyxy = r.boxes.xyxy.cpu().numpy().tolist()
        confs = r.boxes.conf.cpu().numpy().tolist()
        clss = r.boxes.cls.cpu().numpy().astype(int).tolist()
        out.write_text(
            json.dumps(
                {
                    "tile_id": tid,
                    "xyxy": xyxy,
                    "conf": confs,
                    "cls": clss,
                }
            ),
            encoding="utf-8",
        )
    return ddir
