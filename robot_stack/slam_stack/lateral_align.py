"""Lateral offsets between parallel passes of the same corridor, from the two corridor walls (offline, read-only).

For a map already straightened with manhattan.py, passes through the same corridor in opposite directions are parallel
but can sit side by side (no visual loop closure from the opposite direction), which doubles the corridor walls. Here:
  1. the trajectory is split into straight passes along the two corridor axes;
  2. passes of the same corridor (same orientation, lateral centres within MAX_SEP, overlapping >= MIN_OVERLAP) pair up;
  3. in windows of WINDOW m along the overlap, each pass's obstacle cells (its nodes' local grids, current poses) give
     a lateral wall profile; the two strongest peaks on either side of the pass are its walls;
  4. two-wall test: the left-wall shift and the right-wall shift between the passes must agree (|dl - dr| < AGREE) and
     the corridor widths must match, otherwise the window gives nothing (doors, alcoves, one wall unseen).
Accepted windows become lateral-only constraints between a node of each pass (the along-corridor direction stays free),
written to OUT.json for manhattan.py --lateral.

  python lateral_align.py MAP.db OUT.json [--axis-deg A]
"""
import argparse, json, math, sqlite3, zlib
from pathlib import Path
import numpy as np

p = argparse.ArgumentParser(); p.add_argument("db"); p.add_argument("out")
p.add_argument("--axis-deg", type=float); p.add_argument("--min-pass", type=float, default=4.0)
p.add_argument("--max-sep", type=float, default=1.6); p.add_argument("--min-overlap", type=float, default=3.0)
p.add_argument("--window", type=float, default=4.0); p.add_argument("--agree", type=float, default=0.08)
p.add_argument("--max-shift", type=float, default=1.2); p.add_argument("--sigma", type=float, default=0.05)
a = p.parse_args()


def T(m): t = np.eye(4); t[:3] = np.asarray(m, float).reshape(3, 4); return t
def wrap(x): return (x + np.pi) % (2 * np.pi) - np.pi
def mat(b):
    r, c, t = np.frombuffer(bytes(b)[-12:], "<i4"); return zlib.decompress(bytes(b)[:-12]), (r, c, t)


db = sqlite3.connect(Path(a.db).resolve().as_uri() + "?mode=ro", uri=True)
ao, bo = db.execute("select opt_ids,opt_poses from Admin").fetchone()
ids = np.frombuffer(zlib.decompress(bytes(ao)[:-12]), "<i4").astype(int).tolist()
P = {i: T(m) for i, m in zip(ids, np.frombuffer(zlib.decompress(bytes(bo)[:-12]), "<f4").reshape(-1, 3, 4))}
idx = {i: k for k, i in enumerate(ids)}; n = len(ids)
XY = np.array([P[i][:2, 3] for i in ids])
nb = set((f, t) for f, t in db.execute("select from_id,to_id from Link where type=0"))

d = np.diff(XY, axis=0); L = np.linalg.norm(d, axis=1)
axis0 = math.radians(a.axis_deg) if a.axis_deg is not None else float(np.angle(np.sum(L * np.exp(4j * np.arctan2(d[:, 1], d[:, 0])))) / 4)
c0, s0 = math.cos(axis0), math.sin(axis0)
UV = XY @ np.array([[c0, -s0], [s0, c0]])          # u along axis0, v along axis0 + 90 deg

# per-node travel orientation from a +-1.5 m window along the chain
chain_break = [k for k in range(1, n) if (ids[k - 1], ids[k]) not in nb and (ids[k], ids[k - 1]) not in nb]
s = np.concatenate([[0], np.cumsum(L)])
orient = np.full(n, -1)
for k in range(n):
    lo = int(np.searchsorted(s, s[k] - 1.5)); hi = min(n - 1, int(np.searchsorted(s, s[k] + 1.5)))
    if any(lo < b <= hi for b in chain_break) or hi - lo < 2: continue
    dv = UV[hi] - UV[lo]
    if np.linalg.norm(dv) < 2.0: continue                     # turning / stopped
    ang = math.degrees(math.atan2(dv[1], dv[0])) % 180
    if min(ang, 180 - ang) < 15: orient[k] = 0                # along u  (lateral = v)
    elif abs(ang - 90) < 15: orient[k] = 1                    # along v  (lateral = u)

passes = []
k = 0
while k < n:
    if orient[k] < 0: k += 1; continue
    j = k
    while j + 1 < n and orient[j + 1] == orient[k] and (j + 1) not in chain_break: j += 1
    o = orient[k]; lon = UV[k:j + 1, o]; lat = UV[k:j + 1, 1 - o]
    if abs(lon[-1] - lon[0]) >= a.min_pass:
        passes.append(dict(o=int(o), nodes=list(range(k, j + 1)), lo=float(lon.min()), hi=float(lon.max()), lat=float(np.median(lat)),
                           dir=int(np.sign(lon[-1] - lon[0]))))
    k = j + 1
print(f"axis0 {math.degrees(axis0):.1f} deg, nodes {n}, straight passes {len(passes)}", flush=True)

# obstacle cells of every node, in (u, v)
obst = {}
for i, o_ in db.execute("select id, obstacle_cells from Data"):
    if i not in idx or not o_: continue
    raw, (r, c, typ) = mat(o_); ch = {13: 2, 21: 3, 29: 4}.get(typ, 2)
    pts = np.frombuffer(raw, "<f4").reshape(-1, ch)[:, :2]; M = P[i]
    w = pts @ M[:2, :2].T + M[:2, 3]
    obst[idx[i]] = w @ np.array([[c0, -s0], [s0, c0]])

BIN = 0.02; HALF = 2.6
edges_ = np.arange(-HALF, HALF + BIN, BIN); centres = (edges_[:-1] + edges_[1:]) / 2


def walls(pas, w0, w1, ref):
    """Left/right wall lateral positions (relative to ref) of a pass inside the window [w0, w1] along the corridor."""
    o = pas["o"]; pts = [obst[k] for k in pas["nodes"] if k in obst and w0 - 1 <= UV[k, o] <= w1 + 1]
    if not pts: return None
    q = np.concatenate(pts); q = q[(q[:, o] >= w0) & (q[:, o] <= w1)]
    lat = q[:, 1 - o] - ref; lat = lat[np.abs(lat) < HALF]
    if len(lat) < 60: return None
    h, _ = np.histogram(lat, edges_); h = np.convolve(h, np.exp(-0.5 * (np.arange(-5, 6) * BIN / 0.03) ** 2), "same")
    c = pas["lat"] - ref
    left = h * (centres > c + 0.35); right = h * (centres < c - 0.35)           # walls at least 35 cm from the path
    if left.max() < 0.15 * h.max() or right.max() < 0.15 * h.max(): return None
    lw = centres[np.argmax(left)]; rw = centres[np.argmax(right)]
    if not 0.9 < lw - rw < 4.0: return None
    return lw, rw


cons, pairs = [], []
for ia in range(len(passes)):
    for ib in range(ia + 1, len(passes)):
        A, B = passes[ia], passes[ib]
        if A["o"] != B["o"] or abs(A["lat"] - B["lat"]) > a.max_sep: continue
        lo, hi = max(A["lo"], B["lo"]), min(A["hi"], B["hi"])
        if hi - lo < a.min_overlap: continue
        ref = (A["lat"] + B["lat"]) / 2; acc = []; tried = 0
        for w0 in np.arange(lo, hi - a.window / 2, a.window / 2):
            w1 = min(hi, w0 + a.window); tried += 1
            wa, wb = walls(A, w0, w1, ref), walls(B, w0, w1, ref)
            if not wa or not wb: continue
            dl, dr = wb[0] - wa[0], wb[1] - wa[1]
            if abs(dl - dr) > a.agree or abs((wa[0] - wa[1]) - (wb[0] - wb[1])) > a.agree: continue
            delta = (dl + dr) / 2
            if abs(delta) > a.max_shift: continue
            mid = (w0 + w1) / 2; o = A["o"]
            ka = min(A["nodes"], key=lambda k: abs(UV[k, o] - mid)); kb = min(B["nodes"], key=lambda k: abs(UV[k, o] - mid))
            target = (UV[kb, 1 - o] - UV[ka, 1 - o]) - delta          # move B so its walls land on A's
            lat_axis = [-s0, c0] if o == 0 else [c0, s0]
            cons.append(dict(a=ids[ka], b=ids[kb], lateral_axis=lat_axis, target=float(target), sigma=a.sigma, delta=float(delta)))
            acc.append(delta)
        pairs.append(dict(a=ia, b=ib, orient="u" if A["o"] == 0 else "v", dirs=[A["dir"], B["dir"]], lat_sep=round(B["lat"] - A["lat"], 2),
                          overlap_m=round(hi - lo, 1), windows=tried, accepted=len(acc), delta_median=round(float(np.median(acc)), 3) if acc else None))

report = dict(axis0_deg=round(math.degrees(axis0), 2), passes=len(passes), pairs=pairs, constraints=len(cons))
Path(a.out).write_text(json.dumps(dict(report, lateral=cons), indent=1))
for q in pairs:
    if q["accepted"]: print(f"  pair {q['a']}-{q['b']} {q['orient']} dirs {q['dirs']} overlap {q['overlap_m']} m: {q['accepted']}/{q['windows']} windows, offset {q['delta_median']:+.3f} m")
print(f"pairs {len(pairs)}, with accepted windows {sum(1 for q in pairs if q['accepted'])}, lateral constraints {len(cons)} -> {a.out}", flush=True)
