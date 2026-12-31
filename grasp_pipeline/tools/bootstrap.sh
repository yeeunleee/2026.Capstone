#!/usr/bin/env bash
set -euo pipefail
PROJECT_ROOT="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")/.." && pwd)"
cd "$PROJECT_ROOT"
export PATH="/usr/local/cuda/bin:$PATH"
export UV_CACHE_DIR="$PROJECT_ROOT/.cache/uv"
export XDG_CACHE_HOME="$PROJECT_ROOT/.cache"
export GIT_LFS_SKIP_SMUDGE=1

fetch_source() {
    local name="$1" url="$2" revision="$3"
    local destination="$PROJECT_ROOT/vendor/$name"
    if [ -d "$destination/.git" ]; then
        if [ "$(git -C "$destination" rev-parse HEAD)" != "$revision" ]; then
            echo "Unexpected revision in $destination; inspect it before changing sources." >&2
            exit 1
        fi
        return
    fi
    mkdir -p "$destination"
    git init -q "$destination"
    git -C "$destination" remote add origin "$url"
    git -C "$destination" fetch --depth=1 origin "$revision"
    git -C "$destination" checkout --detach "$revision"
}
fetch_source curobo https://github.com/NVlabs/curobo.git 8991ec140f1f03cca2725118575c857aa3aef70e
fetch_source GraspGenX https://github.com/NVlabs/GraspGenX.git 44eb1d77d6d27bc97ee361e3afb717a2115e30a9

if [ ! -x .venv/bin/python ]; then python3 -m venv .venv; fi
if [ ! -x .venv/bin/uv ]; then .venv/bin/python -m pip install uv==0.13.7; fi
# Thor / aarch64 / Python 3.12. CUDA-13 Warp is required for sm_110.
if [ "$(uname -m)" != aarch64 ]; then
    echo 'This bootstrap pins Thor/aarch64 wheels. Select matching wheels on another platform.' >&2
    exit 1
fi
.venv/bin/uv pip install --python .venv/bin/python --default-index https://pypi.org/simple \
    'https://download-r2.pytorch.org/whl/cu130/torch-2.9.1%2Bcu130-cp312-cp312-manylinux_2_28_aarch64.whl' \
    'https://github.com/NVIDIA/warp/releases/download/v1.17.0/warp_lang-1.17.0%2Bcu13-py3-none-manylinux_2_34_aarch64.whl' \
    -e 'vendor/curobo[cu13]' -e 'vendor/GraspGenX[serve]' -e . 'pytest<9' ninja
.venv/bin/uv pip freeze --python .venv/bin/python > requirements.lock
.venv/bin/curobo-grasp doctor --gpu
