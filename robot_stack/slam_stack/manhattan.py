"""Straighten a saved RTAB-Map map with a right-angle corridor prior (Manhattan world), offline.

The 4th-floor corridors run along two perpendicular axes. Odometry heading drift (about 1-2 deg per 10 m, mostly wheel
yaw while the visual correction is gated off) bends long corridors between loop closures; loops alone cannot tell
that the stretch in between is straight. This adds, on top of the DB's own links (odometry + loops, robust kernel on
loops), direction constraints on STRAIGHT stretches of the trajectory:

  direction of travel from node i to the node ~BASE m further along  =  nearest of axis0 + k*90 deg   (sigma SIGMA)

Robot heading itself is not constrained (the robot weaves a little); turns, junction manoeuvres and anything more than
--max-off from an axis are left free. Constraints also get a robust kernel, so a corridor that is genuinely not
axis-aligned switches its own constraints off instead of being forced.

  python manhattan.py MAP.db OUT.db [--base 3.0] [--sigma-deg 1.5] [--max-off-deg 15] [--max-bow 0.15] [--lateral L.json]
--lateral adds lateral_align.py's wall-based offsets between parallel passes (lateral component only, robust).
OUT.db = copy of MAP.db with Admin.opt_poses replaced (z/roll/pitch kept); then grid_assemble.py OUT.db --write.
"""
import argparse, json, math, shutil, sqlite3, zlib
from pathlib import Path
import numpy as np
from scipy.optimize import least_squares
from scipy.sparse import lil_matrix

p = argparse.ArgumentParser(); p.add_argument("db"); p.add_argument("out")
p.add_argument("--types", default="1,2,4"); p.add_argument("--base", type=float, default=3.0)
p.add_argument("--sigma-deg", type=float, default=1.5); p.add_argument("--max-off-deg", type=float, default=15.0)
p.add_argument("--max-bow", type=float, default=0.15, help="max deviation of the stretch from its chord [m]")
p.add_argument("--step", type=float, default=0.7, help="spacing of constraint start nodes along the path [m]")
p.add_argument("--f-scale", type=float, default=2.0)
p.add_argument("--lateral", help="lateral_align.py output: lateral-only constraints between parallel passes")
a = p.parse_args()


def T(m): t = np.eye(4); t[:3] = np.asarray(m, float).reshape(3, 4); return t
def wrap(x): return (x + np.pi) % (2 * np.pi) - np.pi
def xyt(M): return np.array([M[0, 3], M[1, 3], math.atan2(M[1, 0], M[0, 0])])


src = sqlite3.connect(Path(a.db).resolve().as_uri() + "?mode=ro", uri=True)
ao, bo = src.execute("select opt_ids,opt_poses from Admin").fetchone()
ids = np.frombuffer(zlib.decompress(bytes(ao)[:-12]), "<i4").astype(int).tolist()
P0 = {i: T(m) for i, m in zip(ids, np.frombuffer(zlib.decompress(bytes(bo)[:-12]), "<f4").reshape(-1, 3, 4))}
idx = {i: k for k, i in enumerate(ids)}; n = len(ids)
X0 = np.array([xyt(P0[i]) for i in ids])

types = {int(t) for t in a.types.split(",")}
edges = []; nb = {}
for f, t, ty, tr, inf in src.execute("select from_id,to_id,type,transform,information_matrix from Link"):
    if f >= t or f not in idx or t not in idx: continue
    if ty != 0 and ty not in types: continue
    I6 = np.frombuffer(inf, "<f8").reshape(6, 6); I3 = I6[np.ix_([0, 1, 5], [0, 1, 5])]
    edges.append((idx[f], idx[t], xyt(T(np.frombuffer(tr, "<f4"))), np.linalg.cholesky(I3 + np.eye(3) * 1e-9).T, ty != 0))
    if ty == 0: nb.setdefault(idx[f], []).append(idx[t])

# ---- dominant axis from the initial trajectory (direction mod 90 deg, length weighted)
seq = [k for k in range(n)]
chains, cur = [], [0]
for k in range(1, n):   # consecutive optimized nodes joined by a neighbour link form a chain
    if k in nb.get(k - 1, []): cur.append(k)
    else: chains.append(cur); cur = [k]
chains.append(cur)
d = np.diff(X0[:, :2], axis=0); L = np.linalg.norm(d, axis=1); ang = np.arctan2(d[:, 1], d[:, 0])
z = np.sum(L * np.exp(4j * ang)); axis0 = float(np.angle(z) / 4)

# ---- straight-stretch direction constraints
cons = []
for ch in chains:
    if len(ch) < 3: continue
    pos = X0[ch, :2]; s = np.concatenate([[0], np.cumsum(np.linalg.norm(np.diff(pos, axis=0), axis=1))])
    next_start = 0.
    for u in range(len(ch)):
        if s[u] < next_start: continue
        v = int(np.searchsorted(s, s[u] + a.base))
        if v >= len(ch): break
        chord = pos[v] - pos[u]; length = np.linalg.norm(chord)
        if length < 0.8 * a.base: continue          # stopped / turning in place
        phi = math.atan2(chord[1], chord[0])
        k4 = round((phi - axis0) / (math.pi / 2)); target = axis0 + k4 * math.pi / 2
        off = wrap(phi - target)
        if abs(off) > math.radians(a.max_off_deg): continue
        nrm = np.array([-chord[1], chord[0]]) / length
        bow = np.max(np.abs((pos[u:v + 1] - pos[u]) @ nrm))
        if bow > a.max_bow: continue
        cons.append((ch[u], ch[v], target)); next_start = s[u] + a.step
print(f"nodes {n}, db edges {len(edges)}, chains {len(chains)}, axis0 {math.degrees(axis0):.1f} deg, direction constraints {len(cons)}", flush=True)

F = np.array([e[0] for e in edges]); Tt = np.array([e[1] for e in edges]); Z = np.array([e[2] for e in edges])
SI = np.array([e[3] for e in edges]); ROB = np.array([e[4] for e in edges])
CU = np.array([c[0] for c in cons], int); CV = np.array([c[1] for c in cons], int); CT = np.array([c[2] for c in cons])
sig = math.radians(a.sigma_deg)
lat = json.loads(Path(a.lateral).read_text())["lateral"] if a.lateral else []
lat = [c for c in lat if c["a"] in idx and c["b"] in idx]
LA = np.array([idx[c["a"]] for c in lat], int); LB = np.array([idx[c["b"]] for c in lat], int)
LN = np.array([c["lateral_axis"] for c in lat], float).reshape(-1, 2); LT = np.array([c["target"] for c in lat]); LS = np.array([c["sigma"] for c in lat])
print(f"lateral constraints {len(lat)}", flush=True)


def residuals(v, w_e, w_c, w_l=None):
    X = v.reshape(n, 3); a_, b_ = X[F], X[Tt]
    c, s = np.cos(a_[:, 2]), np.sin(a_[:, 2]); dx, dy = b_[:, 0] - a_[:, 0], b_[:, 1] - a_[:, 1]
    pred = np.stack([c * dx + s * dy, -s * dx + c * dy, wrap(b_[:, 2] - a_[:, 2])], 1)
    e = pred - Z; e[:, 2] = wrap(e[:, 2])
    r_e = np.einsum("kij,kj->ki", SI * np.sqrt(w_e)[:, None, None], e).ravel()
    ch = X[CV, :2] - X[CU, :2]
    r_c = np.sqrt(w_c) * wrap(np.arctan2(ch[:, 1], ch[:, 0]) - CT) / sig
    w_l = np.ones(len(lat)) if w_l is None else w_l
    r_l = np.sqrt(w_l) * (np.sum((X[LB, :2] - X[LA, :2]) * LN, axis=1) - LT) / LS if len(lat) else np.zeros(0)
    return np.concatenate([r_e, r_c, r_l, 10.0 * (X[0] - X0[0])])


J = lil_matrix((3 * len(edges) + len(cons) + len(lat) + 3, 3 * n), dtype=np.int8)
for k, (f, t) in enumerate(zip(F, Tt)):
    J[3 * k:3 * k + 3, 3 * f:3 * f + 3] = 1; J[3 * k:3 * k + 3, 3 * t:3 * t + 3] = 1
o = 3 * len(edges)
for k, (u, v_) in enumerate(zip(CU, CV)):
    J[o + k, 3 * u:3 * u + 2] = 1; J[o + k, 3 * v_:3 * v_ + 2] = 1
ol = o + len(cons)
for k, (u, v_) in enumerate(zip(LA, LB)):
    J[ol + k, 3 * u:3 * u + 2] = 1; J[ol + k, 3 * v_:3 * v_ + 2] = 1
J[-3:, 0:3] = 1


def before_after(X):
    ch = X[CV, :2] - X[CU, :2]; off = np.degrees(np.abs(wrap(np.arctan2(ch[:, 1], ch[:, 0]) - CT)))
    return dict(p50=round(float(np.median(off)), 2), p95=round(float(np.percentile(off, 95)), 2))


print("straight-stretch direction error before (deg):", before_after(X0), flush=True)
def lateral_error(X):
    if not len(lat): return None
    e = np.abs(np.sum((X[LB, :2] - X[LA, :2]) * LN, axis=1) - LT)
    return dict(p50_m=round(float(np.median(e)), 3), p95_m=round(float(np.percentile(e, 95)), 3))


print("lateral (wall) error before:", lateral_error(X0), flush=True)
v0 = X0.ravel().copy(); w_e = np.ones(len(edges)); w_c = np.ones(len(cons)); w_l = np.ones(len(lat))
for it in range(8):
    sol = least_squares(lambda v: residuals(v, w_e, w_c, w_l), v0, jac_sparsity=J, method="trf", x_scale="jac", max_nfev=80, xtol=1e-8, ftol=1e-9)
    v0 = sol.x
    r = residuals(v0, np.ones(len(edges)), np.ones(len(cons)), np.ones(len(lat)))
    re = np.linalg.norm(r[:o].reshape(-1, 3), axis=1); rc = np.abs(r[o:o + len(cons)]); rl = np.abs(r[ol:ol + len(lat)])
    w_e_new = np.where(ROB, 1.0 / (1.0 + (re / a.f_scale) ** 2), 1.0); w_c_new = 1.0 / (1.0 + (rc / 3.0) ** 2); w_l_new = 1.0 / (1.0 + (rl / 3.0) ** 2)
    print(f"iter {it}: cost {sol.cost:.1f}, loops off {int(((w_e_new < .1) & ROB).sum())}, direction off {int((w_c_new < .1).sum())}, lateral off {int((w_l_new < .1).sum())}", flush=True)
    done = max(np.max(np.abs(w_e_new - w_e)), np.max(np.abs(w_c_new - w_c)) if len(cons) else 0, np.max(np.abs(w_l_new - w_l)) if len(lat) else 0) < 0.02
    w_e, w_c, w_l = w_e_new, w_c_new, w_l_new
    if done: break

X = v0.reshape(n, 3)
moved = np.linalg.norm(X[:, :2] - X0[:, :2], axis=1)
report = dict(axis0_deg=round(math.degrees(axis0), 2), constraints=len(cons), constraints_off=int((w_c < .1).sum()),
              loops_off=int(((w_e < .1) & ROB).sum()), direction_error_before_deg=before_after(X0), direction_error_after_deg=before_after(X),
              lateral_constraints=len(lat), lateral_off=int((w_l < .1).sum()), lateral_error_before=lateral_error(X0), lateral_error_after=lateral_error(X),
              moved_p50_m=round(float(np.median(moved)), 3), moved_p95_m=round(float(np.percentile(moved, 95)), 3), moved_max_m=round(float(moved.max()), 3))
print(json.dumps(report), flush=True)

shutil.copyfile(a.db, a.out)
out = sqlite3.connect(a.out); poses = []
for k, i in enumerate(ids):
    old = P0[i]; M = old.copy(); x, y, th = X[k]
    dth = th - math.atan2(old[1, 0], old[0, 0]); c, s = math.cos(dth), math.sin(dth)
    M[:3, :3] = np.array([[c, -s, 0], [s, c, 0], [0, 0, 1]]) @ old[:3, :3]; M[0, 3], M[1, 3] = x, y
    poses.append(M[:3].astype("<f4"))
pa = np.ascontiguousarray(np.array(poses, "<f4"))
out.execute("update Admin set opt_ids=?, opt_poses=?, opt_map=NULL",
            (zlib.compress(np.array(ids, "<i4").tobytes()) + np.array([1, n, 4], "<i4").tobytes(),
             zlib.compress(pa.tobytes()) + np.array([1, n * 12, 5], "<i4").tobytes()))
out.commit()
(Path(a.out).with_suffix(".manhattan.json")).write_text(json.dumps(report, indent=1))
print(f"wrote {a.out}", flush=True)
