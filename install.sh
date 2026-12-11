
#!/usr/bin/env bash

set -euo pipefail

cd "$(dirname "${BASH_SOURCE[0]}")"

ENV_DIR="${1:-.venv}"

echo "===== Creating Python environment ====="

uv venv --managed-python --python 3.12 --seed "$ENV_DIR"

source "$ENV_DIR/bin/activate"
python - <<'PY'
import sys
import sysconfig
from pathlib import Path

include = Path(sysconfig.get_path("include"))

print("Python:", sys.version)
print("Interpreter:", sys.executable)
print("Development headers:", include)

for header in ("Python.h", "patchlevel.h"):
    if not (include / header).is_file():
        raise RuntimeError(f"Missing Python header: {header}")

print("Python development headers available.")
PY

echo "===== Installing pinned dependencies ====="

uv pip install --python "$VIRTUAL_ENV/bin/python" \
    -r requirements.txt

echo "===== Locating CUDA toolkit ====="

CUDA_HOME=$(python - <<'PY'
import sysconfig
from pathlib import Path

path = Path(sysconfig.get_paths()["purelib"]) / "nvidia" / "cu13"

if not (path / "bin" / "nvcc").is_file():
    raise RuntimeError(f"CUDA compiler not found in {path}")

print(path)
PY
)

export CUDA_HOME
export CUDAToolkit_ROOT="$CUDA_HOME"
export PATH="$CUDA_HOME/bin:$PATH"

nvcc --version

CUDART=$(find "$CUDA_HOME" \
    -name 'libcudart.so.13' -print -quit)

NVRTC=$(find "$CUDA_HOME" \
    -name 'libnvrtc.so.13' -print -quit)

if [ ! -f "$CUDART" ] || [ ! -f "$NVRTC" ]; then
    echo "Required CUDA libraries not found."
    exit 1
fi

echo "CUDA toolkit: $CUDA_HOME"
echo "CUDA runtime: $CUDART"
echo "NVRTC: $NVRTC"

echo "===== Building OpenEquivariance JAX extension ====="

CMAKE_ARGS="\
-DCUDAToolkit_ROOT=$CUDA_HOME \
-DCUDA_CUDART=$CUDART \
-DCUDA_cudart_LIBRARY=$CUDART \
-DCUDA_nvrtc_LIBRARY=$NVRTC" \
uv pip install \
    --python "$VIRTUAL_ENV/bin/python" \
    "openequivariance_extjax==0.6.8" \
    --no-build-isolation

echo "===== Installing reactive_md ====="

uv pip install \
    --python "$VIRTUAL_ENV/bin/python" \
    --no-deps -e .

echo "===== Checking dependencies ====="

python -m pip check

python - <<'PY'
from importlib.metadata import version

for package in (
    "reactive-md",
    "jax",
    "jaxlib",
    "jax-md",
    "mace-jax",
    "mace-torch",
    "flax",
    "openequivariance",
    "openequivariance_extjax",
):
    print(f"{package}: {version(package)}")
PY

echo "===== Installation complete ====="
echo "Activate with: source $ENV_DIR/bin/activate"

