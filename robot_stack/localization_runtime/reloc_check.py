"""Map consistency through the robot's own relocalization (CricaVPR retrieval + EfficientLoFTR + RGB-D verify).

Every --every-th keyframe of a saved map is relocalized against the map's OTHER passes only (keyframes more than
--gap-s away in time), exactly as engine.Engine.query does; the verified pose is compared with the keyframe's own
optimized pose. In a consistent map both agree; where passes disagree (drift, doubled corridors) the error is large.
Read-only; works on any RTAB-Map DB (no catalog entry needed).

usage (localization_runtime env):  python reloc_check.py MAP.db [--every 5] [--out result.json]
"""
import argparse, json, math, shutil, sys, tempfile, time
from pathlib import Path
import numpy as np
sys.path.insert(0, str(Path(__file__).resolve().parent))
import engine as E

p = argparse.ArgumentParser(); p.add_argument("db"); p.add_argument("--every", type=int, default=5); p.add_argument("--gap-s", type=float, default=60.0)
p.add_argument("--out"); a = p.parse_args()
t0 = time.time(); tmp = Path(tempfile.mkdtemp(prefix="reloccheck_"))
rows = E.export(Path(a.db).resolve(), tmp / "frames")
crica = E.Crica(); ids = [r["id"] for r in rows]
crica.anchors = crica.tokens([E.rgb(rows[i]["rgb"]) for i in np.linspace(0, len(rows) - 1, 8).round().astype(int)])
vec = []
for s in range(0, len(rows), 4): vec.append(crica.encode(crica.tokens([E.rgb(r["rgb"]) for r in rows[s:s + 4]])).cpu().numpy())
vec = np.concatenate(vec); stamps = np.array([r["stamp"] for r in rows])
matcher = E.Efficient(opt=True); w = E.rgb(rows[0]["rgb"]); matcher.match(w, w)
print(f"gallery {len(rows)} frames ready in {time.time()-t0:.0f}s", flush=True)

def yaw(M): return math.atan2(M[1, 0], M[0, 0])
res = []
for qi in range(0, len(rows), a.every):
    q = rows[qi]; scores = vec @ vec[qi]; scores[np.abs(stamps - q["stamp"]) < a.gap_s] = -np.inf
    found = None
    for rank, i in enumerate(np.argsort(-scores)[:5], 1):
        if not np.isfinite(scores[i]): break
        ref = rows[int(i)]; p0, p1, _ = matcher.match(E.rgb(ref["rgb"]), E.rgb(q["rgb"]))
        g, _ = E.verify(p0, p1, E.depth(ref["depth"]), E.depth(q["depth"]), np.asarray(ref["K"]), np.asarray(q["K"]))
        if g["accepted"]:
            rel = np.eye(4); rel[:3, :3] = g["R"]; rel[:3, 3] = g["t"]
            est = np.asarray(ref["map_from_camera"]) @ np.linalg.inv(rel); own = np.asarray(q["map_from_camera"])
            # compare in the ground plane: camera position and the heading of the optical axis
            ez, oz = est[:3, 2], own[:3, 2]
            found = dict(id=q["id"], ref=ref["id"], rank=rank, dt_s=round(abs(ref["stamp"] - q["stamp"]), 1),
                         err_m=float(np.linalg.norm(est[:2, 3] - own[:2, 3])),
                         err_deg=abs(math.degrees(math.atan2(ez[1], ez[0]) - math.atan2(oz[1], oz[0]) + 540) % 360 - 180),
                         x=float(own[0, 3]), y=float(own[1, 3]))
            break
    res.append(found or dict(id=q["id"], ref=None))
shutil.rmtree(tmp, ignore_errors=True)
ok = [r for r in res if r.get("ref")]; e = np.array([r["err_m"] for r in ok]) if ok else np.zeros(1); d = np.array([r["err_deg"] for r in ok]) if ok else np.zeros(1)
summary = dict(db=a.db, queries=len(res), verified=len(ok), verified_ratio=round(len(ok) / max(1, len(res)), 3),
               err_p50_m=round(float(np.median(e)), 3), err_p90_m=round(float(np.percentile(e, 90)), 3), over_0_3m=int((e > 0.3).sum()), over_1m=int((e > 1.0).sum()),
               err_p90_deg=round(float(np.percentile(d, 90)), 2), seconds=round(time.time() - t0))
print(json.dumps(summary, ensure_ascii=False), flush=True)
if a.out: Path(a.out).write_text(json.dumps(dict(summary=summary, results=res), ensure_ascii=False))
