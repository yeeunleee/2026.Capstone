"""Register a refined copy of a saved map as a NEW catalog entry (the original map and its entry stay untouched).

  python register_refined.py REFINED.db --from MAP_ID --name "새 이름" [--note "what was done"]
Copies REFINED.db to maps/map-<now>-<hex>.db, adds the entry (same fields as the source entry, plus refined_from /
refine_note) and prints the new map id.
"""
import argparse, hashlib, json, os, secrets, shutil, sqlite3, time
from pathlib import Path

MAPS = Path(__file__).resolve().parent / "maps"
p = argparse.ArgumentParser(); p.add_argument("db"); p.add_argument("--from", dest="src", required=True); p.add_argument("--name", required=True); p.add_argument("--note", default="")
a = p.parse_args()
cat_path = MAPS / "catalog.json"; catalog = json.loads(cat_path.read_text())
src = catalog[a.src]
mid = time.strftime("map-%Y%m%d-%H%M%S-") + secrets.token_hex(6); dst = MAPS / f"{mid}.db"
shutil.copyfile(a.db, dst)
with sqlite3.connect(dst.as_uri() + "?mode=ro", uri=True) as db: nodes = db.execute("select count(*) from Node").fetchone()[0]
digest = hashlib.sha256(dst.read_bytes()).hexdigest(); now = time.strftime("%Y-%m-%dT%H:%M:%S")
entry = dict(src, name=a.name, file=dst.name, created=now, saved_at=now, nodes=nodes, sha256=digest, refined_from=a.src, refine_note=a.note)
for k in ("observation_sessions",): entry.pop(k, None)
catalog = json.loads(cat_path.read_text()); catalog[mid] = entry      # re-read right before writing
tmp = cat_path.with_suffix(".tmp"); tmp.write_text(json.dumps(catalog, ensure_ascii=False, indent=2)); os.replace(tmp, cat_path)
print(json.dumps({"map_id": mid, **entry}, ensure_ascii=False))
