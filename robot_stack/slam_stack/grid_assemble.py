"""Rebuild the global occupancy grid of an RTAB-Map DB from its per-node local grids and optimized poses, and
store it in Admin (opt_map, opt_map_x_min/y_min/resolution) - what RTAB-Map saves when it closes a map, and what the
places editor / brain read. rtabmap-reprocess output has no stored grid; RTAB-Map's own localization still builds
/map from the same local grids at start.

Each node's ground cells count as free observations and obstacle cells as occupied ones (log-odds, like RTAB-Map's
global occupancy update); a cell is occupied when the hit evidence wins, free when misses win, unknown if never seen.

  python grid_assemble.py MAP.db                 # compare with the stored grid (if any), write nothing
  python grid_assemble.py MAP.db --write         # store the rebuilt grid into MAP.db (modifies that file!)
"""
import argparse, sqlite3, zlib
from pathlib import Path
import numpy as np

p = argparse.ArgumentParser(); p.add_argument("db"); p.add_argument("--write", action="store_true"); p.add_argument("--png")
p.add_argument("--hit", type=float, default=0.85); p.add_argument("--miss", type=float, default=-0.4)
p.add_argument("--exclude", default="", help="node id ranges left out of the grid, e.g. 1252-1316,2098-2171 (passes with no loop closure)")
a = p.parse_args()
RES = 0.05


def mat(b):
    r, c, t = np.frombuffer(bytes(b)[-12:], "<i4"); raw = zlib.decompress(bytes(b)[:-12]); return raw, (r, c, t)


db = sqlite3.connect(Path(a.db).resolve().as_uri() + ("" if a.write else "?mode=ro"), uri=True)
ao, bo = db.execute("select opt_ids,opt_poses from Admin").fetchone()
ids = np.frombuffer(zlib.decompress(bytes(ao)[:-12]), "<i4").astype(int)
P = np.frombuffer(zlib.decompress(bytes(bo)[:-12]), "<f4").reshape(-1, 3, 4); pose = dict(zip(ids.tolist(), P))
obs = []
excl = [tuple(int(v) for v in r.split("-")) for r in a.exclude.split(",") if r]
for i, g, o in db.execute("select id, ground_cells, obstacle_cells from Data"):
    if i not in pose or any(lo <= i <= hi for lo, hi in excl): continue
    M = pose[i]; R, t = M[:2, :2], M[:2, 3]
    for blob, w in ((g, a.miss), (o, a.hit)):
        if not blob: continue
        raw, (r, c, typ) = mat(blob)
        ch = {13: 2, 21: 3, 29: 4}.get(typ, 2)              # CV_32FC2/3/4: x,y(,z,...) in the node frame
        pts = np.frombuffer(raw, "<f4").reshape(-1, ch)[:, :2]
        obs.append((pts @ R.T + t, w))
allp = np.concatenate([q for q, _ in obs]); xmin, ymin = allp.min(0) - 0.5; xmax, ymax = allp.max(0) + 0.5
W, H = int(np.ceil((xmax - xmin) / RES)), int(np.ceil((ymax - ymin) / RES))
L = np.zeros((H, W), np.float32); seen = np.zeros((H, W), bool)
for q, w in obs:
    c = np.floor((q - [xmin, ymin]) / RES).astype(int); c = np.unique(c[:, 1] * W + c[:, 0])   # once per node and cell
    np.add.at(L.reshape(-1), c, w); seen.reshape(-1)[c] = True
L = np.clip(L, -10, 10)
grid = np.full((H, W), -1, np.int8); grid[seen & (L < 0)] = 0; grid[seen & (L >= 0) & (L > 0)] = 100; grid[seen & (L == 0)] = 0
print(f"rebuilt grid {W}x{H} at ({xmin:.2f},{ymin:.2f}); occupied {(grid == 100).sum()}, free {(grid == 0).sum()}")

old = db.execute("select opt_map, opt_map_x_min, opt_map_y_min, opt_map_resolution from Admin").fetchone()
if old[0]:
    raw, (r, c, t) = mat(old[0]); g0 = np.frombuffer(raw, np.int8).reshape(r, c)
    # overlap comparison on a common frame
    ox, oy = int(round((old[1] - xmin) / RES)), int(round((old[2] - ymin) / RES))
    a0 = np.full((H, W), -1, np.int8); ys, xs = slice(max(0, oy), min(H, oy + r)), slice(max(0, ox), min(W, ox + c))
    a0[ys, xs] = g0[ys.start - oy:ys.stop - oy, xs.start - ox:xs.stop - ox]
    both = (a0 != -1) & (grid != -1)
    agree = float(((a0 >= 65) == (grid >= 65))[both].mean())
    occ0 = a0 >= 65; occ1 = grid >= 65
    iou = float((occ0 & occ1).sum() / max(1, (occ0 | occ1).sum()))
    print(f"stored grid {c}x{r}: cell agreement {agree:.3f}, occupied IoU {iou:.3f}, stored occupied {occ0.sum()} vs rebuilt {occ1.sum()}")
if a.png:
    import cv2
    img = np.full((H, W), 205, np.uint8); img[grid == 0] = 255; img[grid == 100] = 30; cv2.imwrite(a.png, img[::-1])
if a.write:
    blob = zlib.compress(grid.tobytes()) + np.array([H, W, 1], "<i4").tobytes()
    db.execute("update Admin set opt_map=?, opt_map_x_min=?, opt_map_y_min=?, opt_map_resolution=?", (blob, float(xmin), float(ymin), RES))
    db.commit(); print("stored into Admin.opt_map")
