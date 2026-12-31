"""Geometric loop closures from depth (wall shape), for passes the visual tools cannot link - above all a corridor
driven in OPPOSITE directions: the RGB views differ completely, but the walls, doors and junctions are the same.

For anchor keyframes every ~0.8 m of path, a local 2D submap is built from the depth images of the keyframes within
+-2.5 m of path (raw odometry, so loop closures cannot distort it; points 0.15-1.6 m above the floor, gripper masked).
Each anchor is matched against anchors of OTHER passes (>= --gap-s apart) that are within --radius in the current
optimized graph, with a correlative search (yaw +-15 deg, shift +-3.5 m, FFT per yaw on a 10 cm likelihood field)
and an ICP refinement. A match is kept only if it is unique (or degenerate along the corridor only - then it
constrains the lateral offset and yaw, not the position along the corridor), and agrees with a neighbouring match
between the same two passes. Accepted links are written as RTAB-Map loop closures (type 1, both directions,
information from the match shape) into a COPY of the database; `rtabmap-reprocess -pub_loops` re-optimizes it.

usage (slam_benchmark venv):  python geo_loops.py IN.db OUT_DIR [--graph OPT.db]   -> OUT_DIR/geo_input.db, geo_links.json
  --graph: take the current optimized poses (initial guesses) from another DB with the same node ids
"""
import argparse, json, math, shutil, sqlite3, struct, subprocess, sys, tempfile, time, zlib
from pathlib import Path
import cv2, numpy as np
from scipy.spatial import cKDTree

ROOT = Path(__file__).resolve().parent; NAV = ROOT.parent
sys.path.insert(0, str(ROOT))
from wrist_mask import gripper_mask

p = argparse.ArgumentParser()
p.add_argument("input"); p.add_argument("out_dir"); p.add_argument("--graph")
p.add_argument("--gap-s", type=float, default=30.0)
p.add_argument("--radius", type=float, default=4.0, help="max distance between anchors in the current graph")
p.add_argument("--anchor-m", type=float, default=0.8)
p.add_argument("--submap-m", type=float, default=2.5)
p.add_argument("--search-m", type=float, default=3.5)
p.add_argument("--search-deg", type=float, default=15.0)
p.add_argument("--min-score", type=float, default=0.45)
p.add_argument("--min-fitness", type=float, default=0.55)
p.add_argument("--max-pairs-per-anchor", type=int, default=3)
p.add_argument("--no-write", action="store_true")
a = p.parse_args()
out = Path(a.out_dir); out.mkdir(parents=True, exist_ok=True)
RES, SIGMA = 0.10, 0.12
LAST_DEBUG = {}


def T(m): t = np.eye(4); t[:3] = np.asarray(m, float).reshape(3, 4); return t
def yaw_of(M): return math.atan2(M[1, 0], M[0, 0])
def wrap(x): return (x + math.pi) % (2 * math.pi) - math.pi
def se2(x, y, th): M = np.eye(4); c, s = math.cos(th), math.sin(th); M[:2, :2] = [[c, -s], [s, c]]; M[0, 3], M[1, 3] = x, y; return M
def opt_poses(path):
    db = sqlite3.connect(Path(path).resolve().as_uri() + "?mode=ro", uri=True)
    ao, bo = db.execute("select opt_ids,opt_poses from Admin").fetchone()
    ids = np.frombuffer(zlib.decompress(bytes(ao)[:-12]), "<i4").astype(int)
    return {int(i): T(m) for i, m in zip(ids, np.frombuffer(zlib.decompress(bytes(bo)[:-12]), "<f4").reshape(-1, 3, 4))}


db = sqlite3.connect(Path(a.input).resolve().as_uri() + "?mode=ro", uri=True)
opt = opt_poses(a.graph or a.input)
raw = {i: T(np.frombuffer(b, "<f4")) for i, b in db.execute("select id,pose from Node") if i in opt}
stamp = {i: s for i, s in db.execute("select id,stamp from Node") if i in opt}
any_link = set()
for f, t in db.execute("select from_id,to_id from Link"): any_link |= {(f, t), (t, f)}
nodes = sorted(opt, key=lambda i: stamp[i])
print(f"nodes {len(nodes)}", flush=True)

# ---- depth -> 2D points in each node's base frame
t0 = time.time(); tmp = Path(tempfile.mkdtemp(prefix="geoloops_")); K, B = {}, {}
for i, dep, cal in db.execute("select id,depth,calibration from Data"):
    if i not in opt or not dep or not cal: continue
    (tmp / f"{i}.depth.bin").write_bytes(dep)
    h = struct.unpack("<11i", cal[:44])
    K[i] = np.frombuffer(cal, "<f8", count=9, offset=44).reshape(3, 3)
    B[i] = T(np.frombuffer(cal, "<f4", count=12, offset=44 + 8 * sum(h[6:10])).reshape(3, 4))
subprocess.run([str(NAV / "relocalization_benchmark/scripts/decode_depth"), str(tmp)], check=True, stdout=subprocess.DEVNULL)
MASK = gripper_mask(640, 480)
scan = {}
for i in nodes:
    if i not in K: continue
    d = cv2.imread(str(tmp / f"{i}.depth.png"), -1)
    if d is None: continue
    if d.shape != MASK.shape: m = cv2.resize(MASK.astype(np.uint8), (d.shape[1], d.shape[0]), interpolation=cv2.INTER_NEAREST).astype(bool)
    else: m = MASK
    step = 6; v, u = np.mgrid[0:d.shape[0]:step, 0:d.shape[1]:step]
    z = d[v, u].astype(np.float32) / 1000.0; keep = (z > 0.3) & (z < 4.5) & ~m[v, u]
    u, v, z = u[keep], v[keep], z[keep]; k = K[i]
    pc = np.stack([(u - k[0, 2]) * z / k[0, 0], (v - k[1, 2]) * z / k[1, 1], z, np.ones_like(z)])
    pb = (B[i] @ pc)[:3]
    sel = (pb[2] > 0.15) & (pb[2] < 1.6)
    scan[i] = pb[:2, sel].T.astype(np.float32)
shutil.rmtree(tmp, ignore_errors=True)
nodes = [i for i in nodes if i in scan]
print(f"depth scans {len(scan)} in {time.time()-t0:.0f}s", flush=True)

# ---- path length along time (raw odometry) and anchors
s = {}; acc = 0.0; prev = None
for i in nodes:
    if prev is not None:
        step_m = float(np.linalg.norm(raw[i][:2, 3] - raw[prev][:2, 3]))
        acc += step_m if step_m < 1.5 else 0.0      # odometry jumps (resets) do not count as path
    s[i] = acc; prev = i
anchors = []; last = -1e9
for i in nodes:
    if s[i] - last >= a.anchor_m: anchors.append(i); last = s[i]
S = np.array([s[i] for i in nodes]); N = np.array(nodes)


def downsample(P, cell=0.05):
    if len(P) == 0: return P
    k = np.floor(P / cell).astype(np.int64); _, idx = np.unique(k[:, 0] * 1000003 + k[:, 1], return_index=True); return P[idx]


def submap(i):
    lo, hi = np.searchsorted(S, s[i] - a.submap_m), np.searchsorted(S, s[i] + a.submap_m, side="right")
    inv = np.linalg.inv(raw[i]); parts = []
    for j in N[lo:hi]:
        if abs(stamp[j] - stamp[i]) > 120: continue       # same pass only
        M = inv @ raw[j]; P = scan[j]
        parts.append(P @ M[:2, :2].T + M[:2, 3])
    return downsample(np.concatenate(parts)) if parts else np.zeros((0, 2), np.float32)


sub = {i: submap(i) for i in anchors}
print('submap points p10/p50/p90:', [int(x) for x in np.percentile([len(v) for v in sub.values()], [10, 50, 90])], flush=True)
print(f"anchors {len(anchors)} (every {a.anchor_m} m), submaps built {time.time()-t0:.0f}s", flush=True)


def match(A, Bp, T0):
    """Pose of anchor A in anchor B's frame. T0: initial guess (current graph). Returns dict or None."""
    if len(A) < 400 or len(Bp) < 400: return "few_points"
    margin = a.search_m + 2.0
    lo = Bp.min(0) - margin; hi = Bp.max(0) + margin
    W, H = int(math.ceil((hi[0] - lo[0]) / RES)), int(math.ceil((hi[1] - lo[1]) / RES))
    occ = np.zeros((H, W), np.uint8); c = ((Bp - lo) / RES).astype(int); occ[c[:, 1], c[:, 0]] = 1
    dist = cv2.distanceTransform((1 - occ).astype(np.uint8), cv2.DIST_L2, 5) * RES
    L = np.exp(-dist**2 / (2 * SIGMA**2)).astype(np.float32); FL = np.fft.rfft2(L)
    smax = int(a.search_m / RES); best = None; th0 = yaw_of(T0)
    for dth in np.radians(np.arange(-a.search_deg, a.search_deg + 0.1, 1.0)):
        th = th0 + dth; R = np.array([[math.cos(th), -math.sin(th)], [math.sin(th), math.cos(th)]])
        P = A @ R.T + T0[:2, 3]; q = ((P - lo) / RES).astype(int)
        ok = (q[:, 0] >= 0) & (q[:, 0] < W) & (q[:, 1] >= 0) & (q[:, 1] < H)
        Sg = np.zeros((H, W), np.float32); np.add.at(Sg, (q[ok, 1], q[ok, 0]), 1.0)
        C = np.fft.irfft2(np.conj(np.fft.rfft2(Sg)) * FL, s=(H, W)) / len(A)   # C[dy,dx] = sum S(x) L(x+d)
        C = np.roll(np.roll(C, smax, 0), smax, 1)[:2 * smax + 1, :2 * smax + 1]  # shifts -smax..smax
        k = np.unravel_index(np.argmax(C), C.shape)
        if best is None or C[k] > best[0]: best = (float(C[k]), th, k, C.copy())
    score, th, (ky, kx), C = best
    yy, xx = np.mgrid[-smax:smax + 1, -smax:smax + 1] * RES
    # ridge = connected high region around the peak; a long thin ridge = corridor (no information along it)
    _, lab = cv2.connectedComponents((C > 0.75 * score).astype(np.uint8)); ridge = lab == lab[ky, kx]
    w = C[ridge] - 0.75 * score + 1e-6; ox, oy = xx[ridge], yy[ridge]
    mu = np.array([np.average(ox, weights=w), np.average(oy, weights=w)])
    cov = np.cov(np.stack([ox, oy]), aweights=w) if ridge.sum() > 2 else np.eye(2) * RES**2
    ev, evec = np.linalg.eigh(cov + np.eye(2) * (0.5 * RES)**2)
    sig_lat, sig_long = float(math.sqrt(ev[0])), float(math.sqrt(ev[1])); ax = evec[:, 1]; lat = np.array([-ax[1], ax[0]])
    corridor = sig_long > 0.3 and sig_long > 3 * sig_lat
    if corridor:
        # along a corridor the walls carry no information: take the point of the ridge axis nearest to the current graph
        k = int(np.argmin(ox**2 + oy**2)); dx, dy = float(ox[k]), float(oy[k])     # high-overlap ridge cell nearest the graph
        lat_d = np.abs((xx - dx) * lat[0] + (yy - dy) * lat[1])
        second = float(C[lat_d > 0.5].max()) if (lat_d > 0.5).any() else 0.0        # a parallel ridge = wrong wall
    else:
        dx, dy = (kx - smax) * RES, (ky - smax) * RES
        if abs(kx - smax) >= smax - 1 or abs(ky - smax) >= smax - 1:
            LAST_DEBUG.update(C=C, th=th, dx=dx, dy=dy, T0=T0, sig=(round(sig_long, 2), round(sig_lat, 2)), ridge_cells=int(ridge.sum()), score=round(score, 2)); return "peak_on_border"
        far = (xx - dx)**2 + (yy - dy)**2 > 0.7**2
        second = float(C[far].max()) if far.any() else 0.0
    unique = second <= 0.85 * score
    # ICP refinement from the correlative estimate (corridor: keep only the lateral part of its translation change)
    M0 = se2(T0[0, 3] + dx, T0[1, 3] + dy, th); M = M0.copy(); tree = cKDTree(Bp)
    for _ in range(12):
        P = A @ M[:2, :2].T + M[:2, 3]; dd, ii = tree.query(P, distance_upper_bound=0.25)
        good = np.isfinite(dd)
        if good.sum() < 200: return "icp_lost"
        X, Y = P[good], Bp[ii[good]]; mx, my = X.mean(0), Y.mean(0)
        U, _, Vt = np.linalg.svd((X - mx).T @ (Y - my)); Rr = (U @ Vt).T
        if np.linalg.det(Rr) < 0: Vt[1] *= -1; Rr = (U @ Vt).T
        tr = my - Rr @ mx; D = np.eye(4); D[:2, :2] = Rr; D[:2, 3] = tr; M = D @ M
        if corridor:
            dt = M[:2, 3] - M0[:2, 3]; M[:2, 3] = M0[:2, 3] + lat * (dt @ lat)
        if np.linalg.norm(tr) < 1e-3: break
    if math.hypot(*(M[:2, 3] - M0[:2, 3])) > 0.5: return "icp_jumped"
    P = A @ M[:2, :2].T + M[:2, 3]; dd, _ = tree.query(P)
    fitness = float((dd < 0.08).mean())
    two_walls = None
    if corridor:
        # wrong-wall test: in the overlapping stretch, both main walls of the target must be met by source points
        al_t, al_s = Bp @ ax, P @ ax; lo_, hi_ = max(al_t.min(), al_s.min()), min(al_t.max(), al_s.max())
        lt, ls = (Bp @ lat)[(al_t > lo_) & (al_t < hi_)], (P @ lat)[(al_s > lo_) & (al_s < hi_)]
        if len(lt) > 50 and len(ls) > 50:
            h, edges_ = np.histogram(lt, bins=np.arange(lt.min() - 0.1, lt.max() + 0.15, 0.05)); ctr = (edges_[:-1] + edges_[1:]) / 2
            w1 = ctr[np.argmax(h)]; h2 = np.where(np.abs(ctr - w1) > 0.8, h, 0)
            if h2.max() > 0.15 * h.max():
                w2 = ctr[np.argmax(h2)]
                f1, f2 = (np.abs(ls - w1) < 0.15).mean(), (np.abs(ls - w2) < 0.15).mean()
                two_walls = bool(min(f1, f2) > 0.08)
    return dict(M=M, score=score, second=second, fitness=fitness, two_walls=two_walls, sig_long=sig_long, sig_lat=sig_lat, unique=unique, corridor=corridor,
                axis_long=ax.tolist(), dth_deg=math.degrees(wrap(th - th0)), shift=float(math.hypot(dx, dy)))


import os
if os.environ.get("GEO_SELFTEST"):
    for i in anchors[::40][:6]:
        for off in [(0, 0, 0), (0.6, -0.4, 6), (1.5, 0.8, -8)]:
            T0 = se2(off[0], off[1], math.radians(off[2]))
            r = match(sub[i], sub[i], T0)
            print("self", i, off, r if isinstance(r, str) else {k: (round(v, 3) if isinstance(v, float) else v) for k, v in r.items() if k not in ("M", "axis_long")},
                  "" if isinstance(r, str) else np.round(r["M"][:2, 3], 3))
    sys.exit(0)

def dbg_draw(path, A, Bp, T0, D):
    path.parent.mkdir(parents=True, exist_ok=True); sc = 40; lo = Bp.min(0) - 5; hi = Bp.max(0) + 5
    W, H = int((hi[0] - lo[0]) * sc), int((hi[1] - lo[1]) * sc); img = np.full((H, W, 3), 255, np.uint8)
    def put(P, col):
        q = ((P - lo) * sc).astype(int); ok = (q[:, 0] >= 0) & (q[:, 0] < W) & (q[:, 1] >= 0) & (q[:, 1] < H); img[H - 1 - q[ok, 1], q[ok, 0]] = col
    put(Bp, (60, 60, 60))
    put(A @ T0[:2, :2].T + T0[:2, 3], (0, 0, 255))
    th = D["th"]; R = np.array([[math.cos(th), -math.sin(th)], [math.sin(th), math.cos(th)]]); put(A @ R.T + T0[:2, 3] + [D["dx"], D["dy"]], (0, 170, 0))
    C = D["C"]; hm = cv2.applyColorMap(cv2.normalize(C, None, 0, 255, cv2.NORM_MINMAX).astype(np.uint8)[::-1], cv2.COLORMAP_JET)
    hm = cv2.resize(hm, (min(300, W), min(300, H))); img[:hm.shape[0], :hm.shape[1]] = hm
    cv2.putText(img, f"grey target, red graph guess, green best (peak {C.max():.2f})", (5, H - 8), cv2.FONT_HERSHEY_SIMPLEX, 0.5, (0, 0, 0), 1)
    cv2.imwrite(str(path), img)

# ---- candidate pairs: anchors of other passes, close in the current graph
P_opt = {i: opt[i][:2, 3] for i in anchors}
pairs = []
for x, i in enumerate(anchors):
    cands = []
    for j in anchors[x + 1:]:
        if stamp[j] - stamp[i] < a.gap_s: continue
        d = float(np.linalg.norm(P_opt[i] - P_opt[j]))
        if d < a.radius: cands.append((d, j))
    used_bins = set()
    for d, j in sorted(cands):
        b = int(stamp[j] // 60)
        if b in used_bins: continue
        used_bins.add(b); pairs.append((i, j))
        if len(used_bins) >= a.max_pairs_per_anchor: break
if os.environ.get("GEO_ONLY"):
    rng = [tuple(int(v) for v in r.split("-")) for r in os.environ["GEO_ONLY"].split(",")]
    inr = lambda k: any(lo_ <= k <= hi_ for lo_, hi_ in rng)
    pairs = [(i, j) for i, j in pairs if inr(i) or inr(j)]
print(f"candidate pairs {len(pairs)}", flush=True)

found = []; rej = {}; t1 = time.time()
for n, (i, j) in enumerate(pairs):
    T0 = np.linalg.inv(opt[j]) @ opt[i]          # pose of i in j's frame (current graph)
    r = match(sub[i], sub[j], T0)
    if n % 200 == 0: print(f"  {n}/{len(pairs)} matched, kept {len(found)}, {time.time()-t1:.0f}s", flush=True)
    if isinstance(r, str):
        rej[r] = rej.get(r, 0) + 1
        if r == "peak_on_border" and rej[r] <= 12: print("   border", i, j, {k: v for k, v in LAST_DEBUG.items() if k in ("sig", "ridge_cells", "score", "dx", "dy")}, flush=True)
        if r == "peak_on_border" and os.environ.get("GEO_DEBUG_DIR") and rej[r] <= 8:
            dbg_draw(Path(os.environ["GEO_DEBUG_DIR"]) / f"border_{rej[r]}_{i}_{j}.png", sub[i], sub[j], T0, LAST_DEBUG)
        continue
    if r["corridor"]:   # corridor: partial overlap is normal, so test the two walls instead of the overall fitness
        why = ("score" if r["score"] < a.min_score else "one_wall" if not r["two_walls"] else "fitness" if r["fitness"] < 0.3 else
               "ambiguous" if not r["unique"] else "yaw" if abs(r["dth_deg"]) > 6 else None)
    else:
        why = ("score" if r["score"] < a.min_score else "fitness" if r["fitness"] < a.min_fitness else
               "ambiguous" if not r["unique"] else "yaw" if abs(r["dth_deg"]) > 6 else None)
    E = np.linalg.inv(T0) @ r["M"]                 # graph error expressed in i's frame
    if os.environ.get("GEO_DUMP"):
        ax_ = np.array(r["axis_long"]); lat_ = np.array([-ax_[1], ax_[0]]); dl = float((r["M"][:2, 3] - T0[:2, 3]) @ lat_)
        th_ = math.atan2(r["M"][1, 0], r["M"][0, 0]); D_ = dict(th=th_, dx=r["M"][0, 3] - T0[0, 3], dy=r["M"][1, 3] - T0[1, 3], C=np.zeros((5, 5)))
        dbg_draw(Path(os.environ["GEO_DUMP"]) / f"{'ok' if not why else why}_{i}_{j}_fit{r['fitness']:.2f}_lat{dl:+.2f}_{'cor' if r['corridor'] else 'full'}.png", sub[i], sub[j], T0, D_)
    if why: rej[why] = rej.get(why, 0) + 1; continue
    found.append(dict(i=i, j=j, M=r["M"], E=(float(E[0, 3]), float(E[1, 3]), yaw_of(E)), **{k: r[k] for k in ("unique", "corridor", "two_walls", "score", "fitness", "sig_long", "sig_lat", "axis_long", "dth_deg", "shift")}))

# ---- consistency: a neighbouring match between the same two passes must agree on the graph error
def agree(x, y):
    if abs(stamp[x["i"]] - stamp[y["i"]]) > 25 or abs(stamp[x["j"]] - stamp[y["j"]]) > 25 or x is y: return False
    # compare corrections in the world frame of j (both expressed as where i should move)
    ex = opt[x["i"]][:2, :2] @ np.array(x["E"][:2]); ey = opt[y["i"]][:2, :2] @ np.array(y["E"][:2]); d = ex - ey
    for z in (x, y):            # corridor matches say nothing along the corridor: drop that component
        if z["corridor"]:
            axw = opt[z["j"]][:2, :2] @ np.array(z["axis_long"]); d = d - axw * (d @ axw)
    return np.linalg.norm(d) < 0.4 and abs(math.degrees(wrap(x["E"][2] - y["E"][2]))) < 4
accepted = [x for x in found if any(agree(x, y) for y in found) or (not x["corridor"] and x["fitness"] > 0.75 and x["score"] > 0.6)]
rej["no_neighbour_agreement"] = len(found) - len(accepted)
print(f"matched {len(found)}, accepted {len(accepted)}; rejected {rej}; {time.time()-t0:.0f}s total", flush=True)

json.dump([{k: (v.tolist() if isinstance(v, np.ndarray) else v) for k, v in x.items()} for x in accepted], open(out / "geo_links.json", "w"))
corr = np.array([math.hypot(x["E"][0], x["E"][1]) for x in accepted]) if accepted else np.zeros(1)
print(json.dumps(dict(accepted=len(accepted), full=sum(not x["corridor"] for x in accepted), corridor_only=sum(x["corridor"] for x in accepted),
                      graph_error_p50_m=round(float(np.median(corr)), 3), graph_error_max_m=round(float(corr.max()), 3))), flush=True)

if not a.no_write:
    aug = out / "geo_input.db"; shutil.copyfile(a.input, aug); w = sqlite3.connect(aug); added = skipped = 0
    for x in accepted:
        f, t = x["j"], x["i"]                         # pose_i = pose_j @ M
        if (f, t) in any_link: skipped += 1; continue
        M = np.asarray(x["M"])
        ax = np.array(x["axis_long"]); lat = np.array([-ax[1], ax[0]])
        s_long = max(0.05, x["sig_lat"] * 1.5) if not x["corridor"] else max(1.5, x["sig_long"] * 3)   # corridor-only: nearly free along it
        s_lat = max(0.04, x["sig_lat"] * 1.5)
        cov = s_long**2 * np.outer(ax, ax) + s_lat**2 * np.outer(lat, lat)
        info = np.zeros((6, 6)); info[:2, :2] = np.linalg.inv(cov); info[2, 2] = info[3, 3] = info[4, 4] = 1e4; info[5, 5] = 1 / math.radians(1.0)**2
        for ff, tt, L, I in [(f, t, M, info), (t, f, np.linalg.inv(M), None)]:
            if I is None:   # reverse link: information in the other node's frame
                R6 = np.eye(6); R6[:2, :2] = np.linalg.inv(M)[:2, :2]; I = R6 @ info @ R6.T
            w.execute("insert into Link(from_id,to_id,type,information_matrix,transform,user_data) values(?,?,?,?,?,NULL)",
                      (int(ff), int(tt), 1, I.astype("<f8").tobytes(), L[:3].astype("<f4").tobytes()))
        added += 1
    w.commit(); w.close(); print(f"wrote {added} links ({skipped} pairs already linked) -> {aug}", flush=True)
