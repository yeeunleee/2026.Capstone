"""Add loop closures to an RTAB-Map database with EfficientLoFTR + planar 3D-3D registration.

RTAB-Map itself is unchanged. For every keyframe we look for keyframes of an *earlier pass*
(time gap > --gap-s) that are close in the current optimized graph and face a similar way, match
them with EfficientLoFTR (gripper pixels masked), register x/y/yaw with both depths
(localization_runtime/prior_registration.planar_register), and keep only strict, graph-consistent
results. Accepted links are written as RTAB-Map loop-closure links (type 1, both directions) into a
copy of the database; `rtabmap-reprocess -pub_loops` then re-optimizes the map with them.

Usage (from slam_stack):  ./loop_augment.bash IN.db OUT_DIR
"""
import argparse, json, math, os, sqlite3, struct, subprocess, sys, tempfile, time, shutil, zlib
from pathlib import Path
import cv2, numpy as np

ROOT = Path(__file__).resolve().parent
NAV = ROOT.parent
sys.path[:0] = [str(NAV / "localization_runtime"), str(NAV / "relocalization_benchmark/scripts"), str(ROOT)]
import prior_registration as pr
from wrist_mask import gripper_mask

p = argparse.ArgumentParser()
p.add_argument("input"); p.add_argument("out_dir")
p.add_argument("--gap-s", type=float, default=20.0)
p.add_argument("--radius", type=float, default=1.5)
p.add_argument("--max-heading", type=float, default=45.0)
p.add_argument("--per-node", type=int, default=3)
p.add_argument("--min-inliers", type=int, default=40)
p.add_argument("--min-ratio", type=float, default=0.2)
p.add_argument("--gate-m", type=float, default=1.0)
p.add_argument("--gate-deg", type=float, default=15.0)
p.add_argument("--reuse-links", action="store_true", help="reuse OUT_DIR/added_links.json instead of matching again")
a = p.parse_args()
out = Path(a.out_dir); out.mkdir(parents=True, exist_ok=True)

def T(m): t = np.eye(4); t[:3] = m; return t
db = sqlite3.connect(Path(a.input).resolve().as_uri() + "?mode=ro", uri=True)
ao, bo = db.execute("select opt_ids,opt_poses from Admin").fetchone()
ids = np.frombuffer(zlib.decompress(ao), "<i4").astype(int)
opt = {int(i): T(m) for i, m in zip(ids, np.frombuffer(zlib.decompress(bo), "<f4").reshape(-1, 3, 4))}
stamp = dict(db.execute("select id,stamp from Node"))
existing = {(f, t) for f, t in db.execute("select from_id,to_id from Link where type in (1,2)")}
# RTAB-Map refuses a second link between the same two nodes (any type), so those pairs are skipped
any_link = set()
for f, t in db.execute("select from_id,to_id from Link"): any_link |= {(f, t), (t, f)}


def write_links(accepted):
    """Copy the input DB and add accepted links (both directions) as RTAB-Map loop closures."""
    aug = out / "augmented_input.db"; shutil.copyfile(a.input, aug)
    w = sqlite3.connect(aug); added = skipped = 0
    for x in accepted:
        if (x["j"], x["k"]) in any_link: skipped += 1; continue
        L = np.asarray(x["link"]); s_xy, s_yaw = x["s_xy"], x["s_yaw"]
        info = np.diag([1 / s_xy**2, 1 / s_xy**2, 1e4, 1e4, 1e4, 1 / s_yaw**2]).astype("<f8").tobytes()
        for f, t, M in [(x["j"], x["k"], L), (x["k"], x["j"], np.linalg.inv(L))]:
            w.execute("insert into Link(from_id,to_id,type,information_matrix,transform,user_data) values(?,?,?,?,?,NULL)",
                      (f, t, 1, info, M[:3].astype("<f4").tobytes()))
        added += 1
    w.commit(); w.close()
    print(f"wrote {aug}: added {added} links, skipped {skipped} pairs RTAB-Map already links", flush=True)


if a.reuse_links and (out / "added_links.json").exists():
    write_links(json.load(open(out / "added_links.json"))); sys.exit(0)

# export frames (rgb, RVL depth -> png via the project decoder), intrinsics and base_from_camera
tmp = Path(tempfile.mkdtemp(prefix="loopaug_")); K = {}; B = {}
for i, im, dep, cal in db.execute("select id,image,depth,calibration from Data"):
    if i not in opt or not im or not dep or not cal: continue
    (tmp / f"{i}.jpg").write_bytes(im); (tmp / f"{i}.depth.bin").write_bytes(dep)
    h = struct.unpack("<11i", cal[:44])
    K[i] = np.frombuffer(cal, "<f8", count=9, offset=44).reshape(3, 3)
    B[i] = T(np.frombuffer(cal, "<f4", count=12, offset=44 + 8 * sum(h[6:10])).reshape(3, 4))
subprocess.run([str(NAV / "relocalization_benchmark/scripts/decode_depth"), str(tmp)], check=True, stdout=subprocess.DEVNULL)
nodes = sorted(K)
MASK = gripper_mask(640, 480)
def img(i):
    g = cv2.imread(str(tmp / f"{i}.jpg")); g[MASK] = 0; return g
def dep(i): return cv2.imread(str(tmp / f"{i}.depth.png"), -1)

xy = {i: opt[i][:2, 3] for i in nodes}; yaw = {i: pr.yaw_of(opt[i]) for i in nodes}
pairs = []
for k in nodes:
    cands = []
    for j in nodes:
        if j >= k or stamp[k] - stamp[j] < a.gap_s: continue
        d = float(np.linalg.norm(xy[k] - xy[j])); dh = abs(pr.wrap(yaw[k] - yaw[j]))
        if d < a.radius and dh < math.radians(a.max_heading): cands.append((d / a.radius + dh / math.radians(a.max_heading), j))
    pairs += [(j, k) for _, j in sorted(cands)[:a.per_node]]
print(f"nodes {len(nodes)}, candidate pairs {len(pairs)}", flush=True)

from bench_models import Efficient
matcher = Efficient(opt=True); w = img(nodes[0]); matcher.match(w, w)
accepted = []; t0 = time.time(); reasons = {}
for n, (j, k) in enumerate(pairs):
    p0, p1, _ = matcher.match(img(j), img(k))
    g = pr.planar_register(p0, p1, dep(j), dep(k), K[j], K[k], B[j], B[k], min_inliers=a.min_inliers, min_ratio=a.min_ratio)
    if not g["accepted"]:
        reasons[g["reason"]] = reasons.get(g["reason"], 0) + 1; continue
    link = np.linalg.inv(g["T"])                     # pose_k = pose_j @ link  (base frames)
    graph = np.linalg.inv(opt[j]) @ opt[k]
    dpos = float(np.linalg.norm(link[:2, 3] - graph[:2, 3])); dyaw = math.degrees(abs(pr.wrap(pr.yaw_of(link) - pr.yaw_of(graph))))
    if dpos > a.gate_m or dyaw > a.gate_deg:
        reasons["graph_gate"] = reasons.get("graph_gate", 0) + 1; continue
    s_xy = max(0.03, 1.5 * (g["residual_median_m"] or 0.03)); s_yaw = 0.02
    accepted.append(dict(j=j, k=k, link=link, s_xy=s_xy, s_yaw=s_yaw, inliers=g["inliers"], ratio=g["inlier_ratio"],
                         dpos=dpos, dyaw=dyaw, new=(j, k) not in existing))
    if n % 500 == 0: print(f"  {n}/{len(pairs)} pairs, accepted {len(accepted)}, {time.time()-t0:.0f}s", flush=True)
print(f"accepted {len(accepted)} ({sum(x['new'] for x in accepted)} not already linked by RTAB-Map); rejected {reasons}", flush=True)
shutil.rmtree(tmp, ignore_errors=True)

json.dump([{k: (v.tolist() if isinstance(v, np.ndarray) else v) for k, v in x.items()} for x in accepted],
          open(out / "added_links.json", "w"))
write_links(accepted)
