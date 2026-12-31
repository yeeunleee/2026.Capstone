#!/usr/bin/env bash
# Add EfficientLoFTR + planar 3D-3D loop closures to a saved RTAB-Map DB, then re-optimize.
#   ./loop_augment.bash maps/map-XXXX.db runs/loop-augment-XXXX [extra loop_augment.py args]
# Writes OUT_DIR/augmented_input.db (input + added links) and OUT_DIR/augmented.db (re-optimized).
# The input map is never modified.
set -eo pipefail
ROOT="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd)"
NAV="$ROOT/.."
IN="$1"; OUT="$2"; shift 2
source "$NAV/scout/activate.bash" >/dev/null 2>&1
export PYTHONDONTWRITEBYTECODE=1 OMP_NUM_THREADS=2
export PYTHONPATH="$NAV/relocalization_benchmark/deps:$NAV/localization_runtime:${PYTHONPATH:-}"
export TORCH_HOME="$NAV/relocalization_benchmark/models/torch" CUDA_CACHE_PATH="$NAV/relocalization_benchmark/.cache/cuda"
nice -n 10 "$NAV/slam_benchmark/.venv/bin/python" -u -B "$ROOT/loop_augment.py" "$IN" "$OUT" "$@"
rtabmap-reprocess -pub_loops "$OUT/augmented_input.db" "$OUT/augmented.db" > "$OUT/reprocess.log" 2>&1
echo "re-optimized map: $OUT/augmented.db"
