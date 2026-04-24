"""Command-line entrypoint: `solarml run --config ...` or per-step subcommands."""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

from solarml import __version__
from solarml.config import load_config
from solarml.detect import run_yolo
from solarml.export import write_outputs
from solarml.join import run_join
from solarml.naip import build_mosaic
from solarml.osm_buildings import run_buildings_pipeline
from solarml.region import write_study_region
from solarml.tile import make_tiles


STEPS = (
    "all",
    "region",
    "buildings",
    "naip",
    "tiles",
    "detect",
    "join",
    "export",
)


def _all(cfg) -> int:
    write_study_region(cfg)
    run_buildings_pipeline(cfg)
    build_mosaic(cfg)
    make_tiles(cfg)
    run_yolo(cfg)
    g = run_join(cfg)
    write_outputs(g, cfg)
    return 0


def _step(cfg, name: str) -> int:
    if name == "region":
        write_study_region(cfg)
    elif name == "buildings":
        run_buildings_pipeline(cfg)
    elif name == "naip":
        build_mosaic(cfg)
    elif name == "tiles":
        make_tiles(cfg)
    elif name == "detect":
        run_yolo(cfg)
    elif name == "join":
        g = run_join(cfg)
        write_outputs(g, cfg)
    elif name == "export":
        g = run_join(cfg)
        write_outputs(g, cfg)
    else:
        return 2
    return 0


def build_parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(
        prog="solarml",
        description="NAIP + OSM + YOLO building solar panel dataset pipeline",
    )
    p.add_argument(
        "-c",
        "--config",
        type=Path,
        default=Path("configs/default.yaml"),
        help="Path to YAML config (default: configs/default.yaml)",
    )
    p.add_argument(
        "--only",
        type=str,
        default="all",
        choices=STEPS,
        help="Run a single step (default: all)",
    )
    p.add_argument(
        "--version", action="version", version="%(prog)s " + __version__
    )
    return p


def main(argv: list[str] | None = None) -> int:
    args = build_parser().parse_args(argv)
    cfg = load_config(args.config)
    if args.only == "all":
        return _all(cfg)
    return _step(cfg, args.only)


if __name__ == "__main__":
    raise SystemExit(main())
