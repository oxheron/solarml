# solarml

Pipeline: **OpenStreetMap building footprints** + **NAIP orthoimagery** (Microsoft Planetary Computer STAC) + **Ultralytics YOLO** → per-building `has_solar`, `confidence`, `solar_area`, and `detection_count`, exported as GeoPackage / GeoJSON.

## System dependencies (Linux / Arch)

- **GDAL** and **GEOS** (for `rasterio`, `geopandas`): e.g. `sudo pacman -S gdal`
- **AMD GPU (ROCm)**: install the **system** ROCm stack so PyTorch’s HIP build can talk to your GPU. On Arch, see the [Arch Wiki ROCm](https://wiki.archlinux.org/title/ROCm) and the packages that match your GPU. Match **system ROCm** to the **PyTorch wheel line** (e.g. [ROCm 7.2 wheels](https://download.pytorch.org/whl/rocm7.2/) on `pytorch.org`). **Python 3.10–3.12** has the broadest prebuilt coverage; 3.13+ may or may not have a wheel for your chosen `rocm7.*` index.

`torch` is **not** pinned inside `pyproject.toml` so a default `pip install` does not pull **NVIDIA CUDA** wheels on a machine that should use **ROCm**.

## Python environment (AMD / ROCm — recommended for this repo)

Use a **PyTorch `pip` index** for your AMD stack, not the default PyPI `torch` (which is often CUDA or CPU). This repo’s indices follow `https://download.pytorch.org/whl/rocm*`, e.g. [rocm7.2](https://download.pytorch.org/whl/rocm7.2/), [rocm7.1](https://download.pytorch.org/whl/rocm7.1/), [rocm7.0](https://download.pytorch.org/whl/rocm7.0/). Pick the line that matches your **system ROCm** and the [get-started](https://pytorch.org/get-started/locally/) matrix.

```bash
cd /path/to/solarml
python3.12 -m venv .venv   # 3.10 / 3.11 / 3.12 have the widest wheel support
source .venv/bin/activate
python -m pip install -U pip

# PyTorch for AMD (ROCm 7.2 is the default in scripts/bootstrap_rocm_venv.sh)
ROCM_VER=7.2
pip install torch torchvision --index-url "https://download.pytorch.org/whl/rocm${ROCM_VER}"

# Then this project (ultralytics reuses the torch in the venv)
pip install -e .
```

One-shot:

```bash
chmod +x scripts/bootstrap_rocm_venv.sh
ROCM_VER=7.2 ./scripts/bootstrap_rocm_venv.sh
# or:  ROCM_VER=7.0  /  ROCM_VER=7.1
```

Quick check:

```bash
python -c "import torch; print('torch', torch.__version__); print('hip', getattr(torch.version,'hip',None)); print('cuda.is_available', torch.cuda.is_available())"
```

On ROCm, `torch.version.hip` should be set and `torch.cuda.is_available()` is often still `True` (HIP uses the CUDA API surface).

## Python environment (CPU only)

For machines without a GPU or for CI:

```bash
pip install torch torchvision --index-url https://download.pytorch.org/whl/cpu
pip install -e .
```

## Python environment (NVIDIA CUDA)

If you use an NVIDIA GPU, use the **CUDA** index from [pytorch.org](https://pytorch.org/get-started/locally/) (e.g. `cu124`, `cu128`) instead of `rocm*`.

```bash
pip install torch torchvision --index-url https://download.pytorch.org/whl/cu124
pip install -e .
```

For a **free Microsoft Planetary Computer API key** (optional, higher rate limits), set `PC_SDK_SUBSCRIPTION_KEY` or use `planetary_computer.settings.set_subscription_key` in a one-off script (see [Planetary Computer docs](https://planetarycomputer.microsoft.com/docs/overview/authentication/)).

## Configuration

Edit `configs/default.yaml`: `bbox` in WGS84, `crs_working` (e.g. `EPSG:32610` for much of the Bay Area), paths, NAIP year, YOLO weights, and `has_solar` thresholds.

Paths in the config are resolved **relative to the config file’s directory**.

## Run the full pipeline

From the repo root (so `configs/default.yaml` resolves):

```bash
solarml --config configs/default.yaml
# or
python -m solarml.cli --config configs/default.yaml
```

Single step:

```bash
solarml --config configs/default.yaml --only buildings
```

Steps: `region`, `buildings`, `naip`, `tiles`, `detect`, `join`, `export`, or `all`.

**Note:** The `buildings` step calls the public **Overpass API** for `way["building"]` in your `bbox` (fair-use limits; use a modest bbox or your own mirror for large regions). The `naip` step queries **Planetary Computer STAC** and mosaics COGs (network). The default YOLO weights (`yolov8n.pt`) are **not** trained for solar panels; swap `yolo.weights` for a solar/PV checkpoint and tune `conf` / `geo_nms_iou` / `has_solar` thresholds.

## Outputs

- `output_gpkg` / `output_geojson` in config: `building_id`, `geometry`, `has_solar`, `confidence`, `solar_area`, `detection_count`, `roof_area_m2`.

## Manual validation sample

```bash
python scripts/validation_sample.py -c configs/default.yaml -n 100
```

Writes a CSV of sample `building_id` + lat/lon for Google Earth (or similar) review.

## License

Project code is provided as-is. Respect licenses for **NAIP**, **OpenStreetMap** (ODbL), **Planetary Computer**, and your **YOLO** weights.
