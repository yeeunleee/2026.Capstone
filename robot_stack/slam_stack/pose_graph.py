"""Robust 2D pose-graph optimization of an RTAB-Map DB, with full control over which links count.

RTAB-Map's own re-run (rtabmap-reprocess) re-detects loops and, with max-error rejection off, lets earlier rejected
links back in. Here the graph is just the links you give it: the DB's links (neighbour + loop types chosen with
--types) plus optional extra links (geo_loops.py's geo_links.json), solved in SE(2) with a Cauchy kernel on the loop
links (odometry links are trusted), starting from --init's optimized poses. Links whose final error is still large
are reported (the kernel has switched them off).

  python pose_graph.py LINKS.db OUT.db --init GRAPH.db [--extra geo_links.json ...] [--types 1,2,4]
OUT.db = copy of LINKS.db with Admin.opt_ids/opt_poses replaced (z, roll, pitch kept from --init); then run
grid_assemble.py OUT.db --write for the occupancy grid.
"""
import argparse, json, math, shutil, sqlite3, zlib
from pathlib import Path
import numpy as np
from scipy.optimize import least_squares
from scipy.sparse import lil_matrix

p = argparse.ArgumentParser(); p.add_argument("links"); p.add_argument("out"); p.add_argument("--init", required=True)
p.add_argument("--extra", nargs="*", default=[]); p.add_argument("--types", default="1,2,4"); p.add_argument("--f-scale", type=float, default=2.0)
p.add_argument("--geo-min-fitness", type=float, default=0.7, help="wrong-wall corridor matches overlap only about half")
p.add_argument("--geo-max-dyaw", type=float, default=6.0)
a = p.parse_args()


def T(m): t = np.eye(4); t[:3] = np.asarray(m, float).reshape(3, 4); return t
def wrap(x): return (x + np.pi) % (2 * np.pi) - np.pi
def xyt(M): return np.array([M[0, 3], M[1, 3], math.atan2(M[1, 0], M[0, 0])])


ini = sqlite3.connect(Path(a.init).resolve().as_uri() + "?mode=ro", uri=True)
ao, bo = ini.execute("select opt_ids,opt_poses from Admin").fetchone()
ids = np.frombuffer(zlib.decompress(bytes(ao)[:-12]), "<i4").astype(int).tolist()
P0 = {i: T(m) for i, m in zip(ids, np.frombuffer(zlib.decompress(bytes(bo)[:-12]), "<f4").reshape(-1, 3, 4))}
idx = {i: k for k, i in enumerate(ids)}; n = len(ids)

db = sqlite3.connect(Path(a.links).resolve().as_uri() + "?mode=ro", uri=True)
types = {int(t) for t in a.types.split(",")}
edges = []   # (k_from, k_to, z(3), sqrt_info(3x3), robust, tag)
for f, t, ty, tr, inf in db.execute("select from_id,to_id,type,transform,information_matrix from Link"):
    if f >= t or f not in idx or t not in idx: continue
    if ty != 0 and ty not in types: continue
    I6 = np.frombuffer(inf, "<f8").reshape(6, 6); I3 = I6[np.ix_([0, 1, 5], [0, 1, 5])]
    edges.append((idx[f], idx[t], xyt(T(np.frombuffer(tr, "<f4"))), np.linalg.cholesky(I3 + np.eye(3) * 1e-9).T, ty != 0, f"db{ty}"))
n_db = len(edges)
for path in a.extra:
    for x in json.load(open(path)):
        f, t = x["j"], x["i"]
        if f not in idx or t not in idx: continue
        if x["fitness"] < a.geo_min_fitness or abs(math.degrees(x["E"][2])) > a.geo_max_dyaw: continue
        M = np.asarray(x["M"]); ax = np.array(x["axis_long"]); lat = np.array([-ax[1], ax[0]])
        T0 = np.linalg.inv(P0[f]) @ P0[t]; dlat = float((M[:2, 3] - T0[:2, 3]) @ lat); dlong = float((M[:2, 3] - T0[:2, 3]) @ ax)
        print(f"  geo {f}->{t} {'corridor' if x['corridor'] else 'full'} fit {x['fitness']:.2f} lateral {dlat:+.2f} m along {dlong:+.2f} m yaw {math.degrees(x['E'][2]):+.1f}")
        s_long = max(0.05, x["sig_lat"] * 1.5) if not x["corridor"] else max(1.5, x["sig_long"] * 3)
        s_lat = max(0.04, x["sig_lat"] * 1.5)
        cov = np.zeros((3, 3)); cov[:2, :2] = s_long**2 * np.outer(ax, ax) + s_lat**2 * np.outer(lat, lat); cov[2, 2] = math.radians(1.0)**2
        edges.append((idx[f], idx[t], xyt(M), np.linalg.cholesky(np.linalg.inv(cov)).T, True, "geo"))
print(f"nodes {n}, edges {len(edges)} ({n_db} from the DB, {len(edges) - n_db} extra)", flush=True)

F = np.array([e[0] for e in edges]); Tt = np.array([e[1] for e in edges]); Z = np.array([e[2] for e in edges])
SI = np.array([e[3] for e in edges]); ROB = np.array([e[4] for e in edges])


def residual(v):
    X = v.reshape(n, 3); a_, b_ = X[F], X[Tt]
    c, s = np.cos(a_[:, 2]), np.sin(a_[:, 2]); dx, dy = b_[:, 0] - a_[:, 0], b_[:, 1] - a_[:, 1]
    pred = np.stack([c * dx + s * dy, -s * dx + c * dy, wrap(b_[:, 2] - a_[:, 2])], 1)
    e = pred - Z; e[:, 2] = wrap(e[:, 2])
    r = np.einsum("kij,kj->ki", SI, e)
    return np.concatenate([r.ravel(), 10.0 * (X[0] - X0[0])])          # gauge: keep the first node where it was


def robust_scale(r):
    """Cauchy on loop edges only: weight w = 1/(1+(|r|/c)^2), applied as sqrt(w) to the whitened residual."""
    return r


X0 = np.array([xyt(P0[i]) for i in ids]); v0 = X0.ravel().copy()
J = lil_matrix((3 * len(edges) + 3, 3 * n), dtype=np.int8)
for k, (f, t) in enumerate(zip(F, Tt)):
    J[3 * k:3 * k + 3, 3 * f:3 * f + 3] = 1; J[3 * k:3 * k + 3, 3 * t:3 * t + 3] = 1
J[-3:, 0:3] = 1


# iteratively reweighted: odometry edges keep weight 1, loop edges get Cauchy weights from the current residuals
w = np.ones(len(edges))
for it in range(6):
    SIw = SI * np.sqrt(w)[:, None, None]
    def res_w(v, SIw=SIw):
        X = v.reshape(n, 3); a_, b_ = X[F], X[Tt]
        c, s = np.cos(a_[:, 2]), np.sin(a_[:, 2]); dx, dy = b_[:, 0] - a_[:, 0], b_[:, 1] - a_[:, 1]
        pred = np.stack([c * dx + s * dy, -s * dx + c * dy, wrap(b_[:, 2] - a_[:, 2])], 1)
        e = pred - Z; e[:, 2] = wrap(e[:, 2]); r = np.einsum("kij,kj->ki", SIw, e)
        return np.concatenate([r.ravel(), 10.0 * (X[0] - X0[0])])
    sol = least_squares(res_w, v0, jac_sparsity=J, method="trf", x_scale="jac", max_nfev=60, xtol=1e-8, ftol=1e-9)
    v0 = sol.x
    r = residual(v0)[:-3].reshape(-1, 3); norm = np.linalg.norm(r, axis=1)
    w_new = np.where(ROB, 1.0 / (1.0 + (norm / a.f_scale) ** 2), 1.0)
    off = int(((w_new < 0.1) & ROB).sum())
    print(f"iter {it}: cost {sol.cost:.1f}, loop edges switched off (w<0.1) {off}", flush=True)
    if np.max(np.abs(w_new - w)) < 0.02: w = w_new; break
    w = w_new

X = v0.reshape(n, 3)
moved = np.linalg.norm(X[:, :2] - X0[:, :2], axis=1)
r = residual(v0)[:-3].reshape(-1, 3); norm = np.linalg.norm(r, axis=1)
tags = np.array([e[5] for e in edges])
report = {t: dict(n=int((tags == t).sum()), off=int(((w < 0.1) & (tags == t)).sum())) for t in sorted(set(tags))}
print(json.dumps(dict(moved_p50_m=round(float(np.median(moved)), 3), moved_p95_m=round(float(np.percentile(moved, 95)), 3), edges_by_tag=report)), flush=True)

shutil.copyfile(a.links, a.out)
out = sqlite3.connect(a.out); poses = []
for k, i in enumerate(ids):
    M = P0[i].copy(); x, y, th = X[k]
    # keep z/roll/pitch from the initial pose, replace x, y, yaw
    old = P0[i]; dth = th - math.atan2(old[1, 0], old[0, 0]); c, s = math.cos(dth), math.sin(dth)
    Rz = np.array([[c, -s, 0], [s, c, 0], [0, 0, 1]]); M[:3, :3] = Rz @ old[:3, :3]; M[0, 3], M[1, 3] = x, y
    poses.append(M[:3].astype("<f4"))
pa = np.ascontiguousarray(np.array(poses, "<f4"))
out.execute("update Admin set opt_ids=?, opt_poses=?, opt_map=NULL",
            (zlib.compress(np.array(ids, "<i4").tobytes()) + np.array([1, n, 4], "<i4").tobytes(),
             zlib.compress(pa.tobytes()) + np.array([1, n * 12, 5], "<i4").tobytes()))
out.commit(); print(f"wrote optimized poses -> {a.out}", flush=True)
