#!/usr/bin/env bash
set -euo pipefail
PROJECT_ROOT="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")/.." && pwd)"
cd "$PROJECT_ROOT"
source activate.sh
# Keep JetPack's TensorRT 10.13.3.9. The upstream installer explicitly exposes
# its system Python bindings on aarch64; no system package is changed here.
uv pip install --python .venv/bin/python --default-index https://pypi.org/simple \
    'cmake>=3.24' 'ml-dtypes==0.5.4' 'onnx==1.21.0' 'onnxscript==0.7.1'
graspgenx-install-fast-inference \
    --release-root "$PROJECT_ROOT/assets/checkpoints/release" \
    --build-directory "$PROJECT_ROOT/build/graspgenx" \
    --library-directory "$PROJECT_ROOT/build/lib" \
    --artifact-directory "$PROJECT_ROOT/assets/native/thor-sm110-d200" \
    --cuda-root /usr/local/cuda --cuda-compiler /usr/local/cuda/bin/nvcc \
    --diffusion-grasps 200 --obb-grasps 50 --jobs 6 --verbose
uv pip freeze --python .venv/bin/python > requirements.lock
