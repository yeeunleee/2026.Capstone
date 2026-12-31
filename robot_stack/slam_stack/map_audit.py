"""Read-only quality audit of a saved RTAB-Map map (no ROS needed).

  python map_audit.py maps/map-XXXX.db [--out runs/audit-XXXX] [--compare other.db]

Reports, and draws OUT/audit.png (grid + optimized trajectory coloured by heading + loop links):
- links by type; for every loop link (global/local-space/user) the residual between the link and the optimized
  graph (consistent < 0.10 m / 3 deg, suspicious > 0.30 m / 5 deg: a false or badly weighted loop pulls the map)
- direction coverage: per 1 m cell, which of the 4 headings (E/N/W/S) the camera looked while mapping
  (relocalization needs a recorded view facing about the same way)
- grid sharpness: occupied cells, and the share of occupied cells in thick (>2 cells) wall bands (blurred/doubled walls)
- with --compare: how far each common node moved between the two optimized graphs
"""
import argparse, json, math, sqlite3, zlib
from pathlib import Path
import numpy as np

TYPES = {0: "neighbor", 1: "global", 2: "local_space", 3: "local_time", 4: "user", 5: "virtual", 6: "neighbor_merged"}
LOOP = (1, 2, 4)


def T(m): t = np.eye(4); t[:3] = np.asarray(m, float).reshape(3, 4); return t
def yaw(M): return math.atan2(M[1, 0], M[0, 0])
def wrap(a): return (a + math.pi) % (2 * math.pi) - math.pi


def load(path):
    db = sqlite3.connect(Path(path).resolve().as_uri() + "?mode=ro", uri=True)
    ao, bo = db.execute("select opt_ids, opt_poses from Admin").fetchone()
    ids = np.frombuffer(zlib.decompress(bytes(ao)[:-12]), "<i4").astype(int)
    P = np.frombuffer(zlib.decompress(bytes(bo)[:-12]), "<f4").reshape(-1, 3, 4)
    opt = {int(i): T(m) for i, m in zip(ids, P)}
    links = [(f, t, ty, T(np.frombuffer(tr, "<f4"))) for f, t, ty, tr in db.execute("select from_id,to_id,type,transform from Link")]
    stamp = dict(db.execute("select id, stamp from Node"))
    blob, xmin, ymin, res = db.execute("select opt_map, opt_map_x_min, opt_map_y_min, opt_map_resolution from Admin").fetchone()
    grid = None
    if blob:
        r, c, _ = np.frombuffer(bytes(blob)[-12:], "<i4"); grid = np.frombuffer(zlib.decompress(bytes(blob)[:-12]), np.int8).reshape(r, c)
    return dict(opt=opt, links=links, stamp=stamp, grid=grid, xmin=xmin, ymin=ymin, res=res)


def residuals(m):
    out = []
    for f, t, ty, L in m["links"]:
        if ty not in LOOP or f > t or f not in m["opt"] or t not in m["opt"]: continue
        E = np.linalg.inv(m["opt"][f] @ L) @ m["opt"][t]
        out.append(dict(f=f, t=t, type=TYPES[ty], dt_s=round(abs(m["stamp"].get(t, 0) - m["stamp"].get(f, 0)), 1),
                        m=float(np.linalg.norm(E[:2, 3])), deg=abs(math.degrees(yaw(E))),
                        x=float(m["opt"][f][0, 3]), y=float(m["opt"][f][1, 3]), x2=float(m["opt"][t][0, 3]), y2=float(m["opt"][t][1, 3])))
    return out


def coverage(m):
    cells = {}
    for M in m["opt"].values():
        k = (math.floor(M[0, 3]), math.floor(M[1, 3])); b = int(((yaw(M) + math.pi / 4) % (2 * math.pi)) // (math.pi / 2))   # 0=E 1=N 2=W 3=S
        cells.setdefault(k, set()).add(b)
    n = len(cells); one = sum(len(v) == 1 for v in cells.values())
    opposite = sum(({0, 2} <= v) or ({1, 3} <= v) for v in cells.values())
    return dict(cells_1m=n, one_direction=one, both_directions=opposite, both_ratio=round(opposite / max(1, n), 3)), cells


def sharpness(m):
    g = m["grid"]
    if g is None: return {}
    occ = g >= 65
    # wall thickness across the wall: count occupied runs along rows and columns; long runs perpendicular to walls = thick
    thick = np.zeros_like(occ)
    for axis in (0, 1):
        a = occ if axis == 0 else occ.T
        run = np.zeros_like(a, dtype=np.int32)
        for i in range(a.shape[1]):
            run[:, i] = np.where(a[:, i], (run[:, i - 1] + 1) if i else 1, 0)
        # cells in runs longer than 3 along BOTH axes are blobs (thick/doubled walls), not thin wall lines
        full = np.zeros_like(a)
        for r_ in range(a.shape[0]):
            row = run[r_]; ends = np.where((row > 0) & (np.append(row[1:], 0) == 0))[0]
            for e in ends:
                if row[e] > 3: full[r_, e - row[e] + 1:e + 1] = True
        thick = (thick | full) if axis == 0 else thick
        if axis == 0: along_rows = full
        else: along_cols = full.T
    blob = along_rows & along_cols
    return dict(occupied_cells=int(occ.sum()), free_cells=int((g == 0).sum()), thick_wall_ratio=round(float(blob.sum()) / max(1, int(occ.sum())), 3))


def draw(m, res_links, cells, path):
    import cv2
    g = m["grid"]; s = 4
    if g is None:       # no stored grid (e.g. rtabmap-reprocess output): blank canvas around the trajectory
        xs = [M[0, 3] for M in m["opt"].values()]; ys = [M[1, 3] for M in m["opt"].values()]
        m = dict(m, xmin=min(xs) - 3, ymin=min(ys) - 3, res=0.05); g = np.full((int((max(ys) - min(ys) + 6) / 0.05), int((max(xs) - min(xs) + 6) / 0.05)), 0, np.int8)
    img = np.full((*g.shape, 3), 205, np.uint8); img[g == 0] = 255; img[g >= 65] = 40
    img = cv2.resize(img[::-1], (g.shape[1] * s, g.shape[0] * s), interpolation=cv2.INTER_NEAREST)
    H = img.shape[0]
    px = lambda x, y: (int((x - m["xmin"]) / m["res"] * s), int(H - (y - m["ymin"]) / m["res"] * s))
    hue = lambda a: tuple(int(c) for c in cv2.cvtColor(np.uint8([[[int((math.degrees(a) % 360) / 2), 255, 220]]]), cv2.COLOR_HSV2BGR)[0, 0])
    for M in m["opt"].values():
        p = px(M[0, 3], M[1, 3]); a = yaw(M); q = (int(p[0] + 9 * math.cos(a)), int(p[1] - 9 * math.sin(a)))
        cv2.arrowedLine(img, p, q, hue(a), 1, tipLength=0.4)
    for r in res_links:
        col = (0, 0, 230) if (r["m"] > 0.3 or r["deg"] > 5) else (0, 170, 0) if (r["m"] < 0.1 and r["deg"] < 3) else (0, 160, 230)
        cv2.line(img, px(r["x"], r["y"]), px(r["x2"], r["y2"]), col, 2 if col == (0, 0, 230) else 1)
    for (cx, cy), v in cells.items():
        if len(v) == 1: cv2.rectangle(img, px(cx, cy + 1), px(cx + 1, cy), (0, 120, 255), 1)
    legend = ["heading colour: E red / N green-yellow / W cyan / S purple", "loop links: green consistent, orange so-so, red suspicious (>0.3 m or >5 deg)",
              "orange boxes: 1 m cells seen from one direction only"]
    for i, t in enumerate(legend): cv2.putText(img, t, (10, 22 + 22 * i), cv2.FONT_HERSHEY_SIMPLEX, 0.55, (0, 0, 0), 1, cv2.LINE_AA)
    cv2.imwrite(str(path), img)


def summary(m):
    res_links = residuals(m)
    by_type = {}
    for f, t, ty, _ in m["links"]:
        if f < t: by_type[TYPES.get(ty, str(ty))] = by_type.get(TYPES.get(ty, str(ty)), 0) + 1
    mm = np.array([r["m"] for r in res_links]) if res_links else np.zeros(1); dd = np.array([r["deg"] for r in res_links]) if res_links else np.zeros(1)
    cov, cells = coverage(m)
    s = dict(nodes_optimized=len(m["opt"]), links=by_type, loop_links=len(res_links),
             loop_residual=dict(p50_m=round(float(np.median(mm)), 3), p95_m=round(float(np.percentile(mm, 95)), 3), max_m=round(float(mm.max()), 3),
                                p95_deg=round(float(np.percentile(dd, 95)), 2), suspicious=int(((mm > 0.3) | (dd > 5)).sum()),
                                consistent=int(((mm < 0.1) & (dd < 3)).sum())),
             worst=sorted(res_links, key=lambda r: -r["m"])[:8], coverage=cov, grid=sharpness(m),
             extent_m=[round(min(M[0, 3] for M in m["opt"].values()), 1), round(max(M[0, 3] for M in m["opt"].values()), 1),
                       round(min(M[1, 3] for M in m["opt"].values()), 1), round(max(M[1, 3] for M in m["opt"].values()), 1)])
    for w in s["worst"]:
        for k in ("m", "deg", "x", "y", "x2", "y2"): w[k] = round(w[k], 3)
    return s, res_links, cells


if __name__ == "__main__":
    p = argparse.ArgumentParser(); p.add_argument("db"); p.add_argument("--out"); p.add_argument("--compare")
    a = p.parse_args(); m = load(a.db); s, res_links, cells = summary(m)
    if a.compare:
        o = load(a.compare); common = sorted(set(m["opt"]) & set(o["opt"]))
        d = np.array([np.linalg.norm(m["opt"][i][:2, 3] - o["opt"][i][:2, 3]) for i in common])
        s["moved_vs_compare"] = dict(common=len(common), p50_m=round(float(np.median(d)), 3), p95_m=round(float(np.percentile(d, 95)), 3), max_m=round(float(d.max()), 3))
    if a.out:
        out = Path(a.out); out.mkdir(parents=True, exist_ok=True); (out / "audit.json").write_text(json.dumps(s, indent=1, ensure_ascii=False))
        draw(m, res_links, cells, out / "audit.png")
    print(json.dumps(s, ensure_ascii=False, indent=1))
