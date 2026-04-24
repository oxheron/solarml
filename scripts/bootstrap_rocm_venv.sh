#!/usr/bin/env bash
# Create .venv and install PyTorch (ROCm wheels) + solarml.
# AMD GPU: install system ROCm first (see README). Set ROCM_VER to match PyTorch + your driver (7.0, 7.1, 7.2, ...).
set -euo pipefail
REPO_ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
cd "$REPO_ROOT"
ROCM_VER="${ROCM_VER:-7.2}"
PY="${PYTHON:-python3}"
VENV="${VENV:-.venv}"
INDEX="https://download.pytorch.org/whl/rocm${ROCM_VER}"

if [[ ! -d "$VENV" ]]; then
  "$PY" -m venv "$VENV"
fi
# shellcheck source=/dev/null
source "${VENV}/bin/activate"
python -m pip install -U pip
echo "Installing torch + torchvision from ${INDEX} ..."
python -m pip install torch torchvision --index-url "$INDEX"
echo "Installing solarml (ultralytics will use the torch already in the venv) ..."
python -m pip install -e .

# If a dependency pulled a non-ROCm torch, put ROCm back.
if ! python -c "import torch; v = getattr(torch.version, 'hip', None); assert v, 'Not a ROCm build: torch.version.hip is missing'" 2>/dev/null; then
  echo "Warning: PyTorch does not look like a ROCm build; forcing reinstall from ${INDEX} ..."
  python -m pip install --force-reinstall torch torchvision --index-url "$INDEX"
fi

python - <<'PY'
import torch
print("torch:", torch.__version__)
print("hip (ROCm):", getattr(torch.version, "hip", None))
print("cuda.is_available (often True on ROCm):", torch.cuda.is_available())
if torch.cuda.is_available():
    print("device 0:", torch.cuda.get_device_name(0))
PY
