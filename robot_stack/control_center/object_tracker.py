"""Probabilistic object tracker for missions/object_approach.py. Same family as control_center/object_memory.py
(Bernoulli existence, gated global-nearest-neighbour association), plus the two things object_memory lacks:

  * negative evidence: a confirmed-or-tentative track that lies inside the camera's verified view and gets no
    detection loses existence probability, so ghosts (duplicates after a pose jump, one-off false positives) die;
  * pose-jump re-anchoring: when map->odom changes (relocalization), every track is moved by the same correction,
    so objects stay consistent with the robot's new map pose instead of splitting into two.

Measurement noise is range dependent (sigma ~ 0.02 + 0.012 d^2, tangential a third), not a fixed 0.1 m.
"""
import math
import itertools
import numpy as np
from scipy.optimize import linear_sum_assignment

GATE = 9.21          # chi2(2) 99 %
LOGIT_HIT, LOGIT_MISS, LOGIT_MAX = 1.1, -0.7, 6.0
BIRTH_R, CONFIRM_R, DELETE_R = 0.25, 0.95, 0.05
_ids = itertools.count(1)


def logit(p): return math.log(p / (1 - p))
def sigm(x): return 1 / (1 + math.exp(-x))


def meas_cov(robot, z):
    dx, dy = z[0] - robot['x'], z[1] - robot['y']; d = max(.3, math.hypot(dx, dy)); a = math.atan2(dy, dx)
    sr = .02 + .012 * d * d + .03; st = sr / 3 + .02            # + map/extrinsic floor
    R = np.array([[math.cos(a), -math.sin(a)], [math.sin(a), math.cos(a)]])
    return R @ np.diag([sr * sr, st * st]) @ R.T


class Track:
    def __init__(s, label, z, P, now):
        s.id = next(_ids); s.label = label; s.x = np.array(z, float); s.P = P.copy(); s.l = logit(BIRTH_R)
        s.hits = 1; s.misses = 0; s.first = s.last = now
    @property
    def r(s): return sigm(s.l)
    @property
    def sigma(s): return math.sqrt(max(np.linalg.eigvalsh(s.P)))
    def as_dict(s): return {'id': s.id, 'label': s.label, 'x': float(s.x[0]), 'y': float(s.x[1]), 'r': round(s.r, 3),
                            'sigma': round(s.sigma, 3), 'hits': s.hits, 'misses': s.misses}


class Tracker:
    def __init__(s, q=1e-4, *, confirm_r=CONFIRM_R, logit_miss=LOGIT_MISS):
        s.tracks = []; s.q = q; s.last_t = None
        s.confirm_r = confirm_r
        s.logit_miss = logit_miss

    def confirmed(s, max_sigma=.15): return [t for t in s.tracks if t.r >= s.confirm_r and t.sigma <= max_sigma]
    def get(s, tid): return next((t for t in s.tracks if t.id == tid), None)

    def correct(s, dx, dy, dth, cx, cy):
        """Apply a map-frame rigid correction (rotation dth about (cx, cy), then translation) to every track."""
        c, n = math.cos(dth), math.sin(dth); R = np.array([[c, -n], [n, c]])
        for t in s.tracks:
            t.x = R @ (t.x - [cx, cy]) + [cx, cy] + [dx, dy]; t.P = R @ t.P @ R.T

    def update(s, rows, now, robot, visible):
        """Update tracks and return the current observations matched to retained track IDs."""
        if s.last_t is not None:
            for t in s.tracks: t.P = t.P + np.eye(2) * s.q * max(0., now - s.last_t)
        s.last_t = now
        Z = [(r['label'], np.array([r['x'], r['y']]), meas_cov(robot, (r['x'], r['y']))) for r in rows]
        n, m = len(s.tracks), len(Z); used_t, used_z = set(), set()
        matches = {}
        if n and m:
            C = np.full((n, m), 1e6)
            for i, t in enumerate(s.tracks):
                for j, (lab, z, R) in enumerate(Z):
                    if lab != t.label: continue
                    S = t.P + R; d = z - t.x; d2 = float(d @ np.linalg.solve(S, d))
                    if d2 <= GATE: C[i, j] = d2 + math.log(np.linalg.det(S))
            for i, j in zip(*linear_sum_assignment(C)):
                if C[i, j] >= 1e5: continue
                t = s.tracks[i]; lab, z, R = Z[j]
                S = t.P + R; K = t.P @ np.linalg.inv(S); t.x = t.x + K @ (z - t.x); t.P = (np.eye(2) - K) @ t.P
                t.l = min(LOGIT_MAX, t.l + LOGIT_HIT); t.hits += 1; t.misses = 0; t.last = now
                used_t.add(i); used_z.add(j)
                matches[t.id] = rows[j]
        for i, t in enumerate(s.tracks):
            if i in used_t: continue
            if visible(t.x[0], t.x[1]):                      # should have been seen: negative evidence
                t.l += s.logit_miss; t.misses += 1
        s.tracks = [t for t in s.tracks if t.r > DELETE_R]
        for j, (lab, z, R) in enumerate(Z):
            if j not in used_z and len(s.tracks) < 200:
                track = Track(lab, z, R, now)
                s.tracks.append(track)
                matches[track.id] = rows[j]
        # merge same-label tracks that converged onto each other
        keep = []
        for t in sorted(s.tracks, key=lambda t: -t.hits):
            o = next((k for k in keep if k.label == t.label and float((t.x - k.x) @ np.linalg.solve(t.P + k.P, t.x - k.x)) <= GATE), None)
            if o: o.hits += t.hits; o.l = max(o.l, t.l)
            else: keep.append(t)
        s.tracks = keep
        return {track.id: matches[track.id] for track in keep if track.id in matches}
