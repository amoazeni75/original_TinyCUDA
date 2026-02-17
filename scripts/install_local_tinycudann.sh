#!/usr/bin/env bash
set -euo pipefail

ROOT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
PYTHON_BIN="${PYTHON_BIN:-python}"
NVCC_PATH="${NVCC_PATH:-$(which nvcc 2>/dev/null || echo /usr/local/cuda/bin/nvcc)}"
GPU_ARCH="${TCNN_CUDA_ARCHITECTURES:-89}"
MAX_JOBS="${MAX_JOBS:-20}"

echo "[tinycudann] root: ${ROOT_DIR}"
echo "[tinycudann] python: ${PYTHON_BIN}"
echo "[tinycudann] nvcc: ${NVCC_PATH}"
echo "[tinycudann] arch: ${GPU_ARCH}"
echo "[tinycudann] max jobs: ${MAX_JOBS}"

cd "${ROOT_DIR}"

mkdir -p build_debug
cmake -S . -B build_debug \
  -DCMAKE_BUILD_TYPE=Debug \
  -DCMAKE_CUDA_COMPILER="${NVCC_PATH}" \
  -DCMAKE_CXX_COMPILER=/usr/bin/g++ \
  -DCMAKE_CUDA_ARCHITECTURES="${GPU_ARCH}" \
  -DCMAKE_CXX_FLAGS_DEBUG="-g -O0 -frtti -rdynamic" \
  -DCMAKE_CUDA_FLAGS="-G -O0 -Xcompiler -frtti -Xcompiler=-L/usr/lib/x86_64-linux-gnu" \
  -DCMAKE_CUDA_HOST_COMPILER=/usr/bin/g++ \
  -DTCNN_BUILD_EXAMPLES=ON
cmake --build build_debug -j4

cd bindings/torch

rm -rf tinycudann_bindings tinycudann.egg-info build src dependencies
ln -s ../../src src
ln -s ../../dependencies dependencies
mkdir -p tinycudann_bindings
touch tinycudann_bindings/__init__.py

"${PYTHON_BIN}" -m pip uninstall -y tinycudann tinycudann_bindings || true

"${PYTHON_BIN}" - <<'PY'
import pathlib
import site

for d in site.getsitepackages():
    p = pathlib.Path(d)
    for pat in ("__editable__.tinycudann-*.pth", "__editable___tinycudann_*_finder.py"):
        for f in p.glob(pat):
            try:
                f.unlink()
            except FileNotFoundError:
                pass

    easy = p / "easy-install.pth"
    if easy.exists():
        lines = [ln for ln in easy.read_text().splitlines() if "tinycudann-" not in ln]
        easy.write_text("\n".join(lines) + ("\n" if lines else ""))
PY

TCNN_CUDA_ARCHITECTURES="${GPU_ARCH}" MAX_JOBS="${MAX_JOBS}" \
  "${PYTHON_BIN}" setup.py build_ext --inplace

TCNN_CUDA_ARCHITECTURES="${GPU_ARCH}" MAX_JOBS="${MAX_JOBS}" \
  "${PYTHON_BIN}" -m pip install -v -e . --no-build-isolation --no-deps

"${PYTHON_BIN}" - <<'PY'
import glob
import inspect
import pathlib
import tinycudann as tcnn

pkg = pathlib.Path(tcnn.__file__).resolve().as_posix()
print("[tinycudann] import:", pkg)
if "/bindings/torch/tinycudann/" not in pkg:
    raise RuntimeError(f"Unexpected tinycudann import path: {pkg}")

sig = str(inspect.signature(tcnn.Network.__init__))
print("[tinycudann] Network signature:", sig)

bind_dir = pathlib.Path(pkg).parent.parent / "tinycudann_bindings"
mods = sorted(glob.glob(str(bind_dir / "_*_C*.so")))
print("[tinycudann] compiled modules:", mods)
if not mods:
    raise RuntimeError("No tinycudann_bindings shared objects were built.")
PY

echo "[tinycudann] local install completed."
