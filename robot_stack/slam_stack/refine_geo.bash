#!/usr/bin/env bash
# One round of geometric (depth wall-shape) loop closures + robust re-optimization + audit. The inputs are never modified.
#   ./refine_geo.bash LINKS_IN.db GRAPH.db OUT_DIR [geo_loops.py args]
#   LINKS_IN.db: database whose links are kept (original or a previous round's geo_input.db)
#   GRAPH.db:    its current optimized graph (initial guesses), e.g. the previous round's opt.db
# Writes OUT_DIR/geo_input.db (LINKS_IN + new links), OUT_DIR/opt.db (re-optimized), OUT_DIR/audit/ (audit.json, audit.png)
set -eo pipefail
ROOT="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd)"; NAV="$ROOT/.."
IN="$1"; GRAPH="$2"; OUT="$3"; shift 3; mkdir -p "$OUT"
source "$NAV/scout/activate.bash" >/dev/null 2>&1
export PYTHONDONTWRITEBYTECODE=1 OMP_NUM_THREADS=4
PY="$NAV/slam_benchmark/.venv/bin/python"
nice -n 5 "$PY" -u -B "$ROOT/geo_loops.py" "$IN" "$OUT" --graph "$GRAPH" --search-m 6 --radius 5 "$@" | tee "$OUT/geo.log" | grep -v "matched, kept\|border "
# robust (Vertigo) optimization instead of RTAB-Map's max-error rejection, which throws away the large corrections we need
nice -n 5 rtabmap-reprocess -pub_loops --RGBD/OptimizeMaxError 0 --Optimizer/Robust true "$OUT/geo_input.db" "$OUT/opt.db" > "$OUT/reprocess.log" 2>&1
"$PY" -B "$ROOT/map_audit.py" "$OUT/opt.db" --out "$OUT/audit" --compare "$GRAPH" > "$OUT/audit.log"
python3 -c 'import json,sys; d=json.load(open(sys.argv[1])); d.pop("worst"); print(json.dumps(d, ensure_ascii=False))' "$OUT/audit/audit.json"
