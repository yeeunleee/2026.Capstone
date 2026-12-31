"""Odometry-prior guided relocalization pieces. No robot interfaces.

- select_candidates: keyframes near the odometry-predicted pose (radius grows with uncertainty),
  optionally merged with global-retrieval candidates as a fallback.
- planar_register: 3D-3D registration of matched RGB-D points in the robot base frame, solving only
  x, y, yaw (the robot drives on a floor), with 2-point RANSAC. Uses depth from both images.
- prior_gate: accept a pose only if it is consistent with the odometry prediction (Mahalanobis test).
"""
import math
import numpy as np


def yaw_of(T):
    return math.atan2(T[1, 0], T[0, 0])


def wrap(a):
    return (a + math.pi) % (2 * math.pi) - math.pi


def planar_T(x, y, yaw):
    c, s = math.cos(yaw), math.sin(yaw)
    T = np.eye(4); T[:2, :2] = [[c, -s], [s, c]]; T[0, 3] = x; T[1, 3] = y
    return T


def select_candidates(prior_base, sigma_xy, sigma_yaw, rows, map_from_base, allowed=None,
                      k=5, max_heading=math.radians(60), min_radius=1.0):
    """Keyframes whose base pose lies within 3 sigma (+min_radius) of the prior and faces a similar way."""
    radius = min_radius + 3.0 * sigma_xy
    heading_tol = min(math.pi, max_heading + 3.0 * sigma_yaw)
    px, py, pyaw = prior_base[0, 3], prior_base[1, 3], yaw_of(prior_base)
    out = []
    for i, r in enumerate(rows):
        if allowed is not None and r["id"] not in allowed:
            continue
        T = map_from_base[i]
        d = math.hypot(T[0, 3] - px, T[1, 3] - py)
        dh = abs(wrap(yaw_of(T) - pyaw))
        if d <= radius and dh <= heading_tol:
            out.append((d / max(radius, 1e-6) + dh / max(heading_tol, 1e-6), i))
    out.sort()
    return [i for _, i in out[:k]]


def backproject(pts, depth, K, zmin=0.25, zmax=6.0):
    uv = np.rint(pts).astype(int)
    uv[:, 0] = uv[:, 0].clip(0, depth.shape[1] - 1); uv[:, 1] = uv[:, 1].clip(0, depth.shape[0] - 1)
    z = depth[uv[:, 1], uv[:, 0]].astype(np.float64) * 0.001
    ok = (z > zmin) & (z < zmax)
    rays = np.column_stack([pts, np.ones(len(pts))]) @ np.linalg.inv(K).T
    return rays * z[:, None], ok, z


def _fit2d(a, b):
    """Least-squares 2D rigid transform mapping a -> b (Nx2)."""
    ca, cb = a.mean(0), b.mean(0)
    H = (a - ca).T @ (b - cb)
    yaw = math.atan2(H[0, 1] - H[1, 0], H[0, 0] + H[1, 1])
    c, s = math.cos(yaw), math.sin(yaw)
    t = cb - np.array([[c, -s], [s, c]]) @ ca
    return t[0], t[1], yaw


def planar_register(p_ref, p_qry, d_ref, d_qry, K_ref, K_qry, B_ref, B_qry, iters=300, seed=0,
                    min_inliers=15, min_bins=3, roi=(640, 352), min_ratio=0.0):
    """Returns dict with accepted flag, T (base_query_from_base_ref, 4x4), inlier stats."""
    out = {"accepted": False, "reason": "too_few_matches", "matches": int(len(p_ref))}
    if len(p_ref) < 8:
        return out
    Xr, okr, zr = backproject(p_ref, d_ref, K_ref)
    Xq, okq, zq = backproject(p_qry, d_qry, K_qry)
    ok = okr & okq
    out["valid_both_depth"] = int(ok.sum())
    if ok.sum() < 8:
        out["reason"] = "too_few_valid_depth"; return out
    Xr, Xq, zq_ok, pq = Xr[ok], Xq[ok], zq[ok], p_qry[ok]
    Br = (B_ref[:3, :3] @ Xr.T).T + B_ref[:3, 3]
    Bq = (B_qry[:3, :3] @ Xq.T).T + B_qry[:3, 3]
    thr = 0.04 + 0.03 * zq_ok                    # D435 depth noise grows with range
    zres_ok = np.abs(Br[:, 2] - Bq[:, 2]) < 2 * thr   # planar motion keeps heights
    rng = np.random.default_rng(seed)
    best, best_n = None, 0
    n = len(Br)
    for _ in range(iters):
        i, j = rng.choice(n, 2, replace=False)
        if np.linalg.norm(Br[i, :2] - Br[j, :2]) < 0.2:
            continue
        x, y, yaw = _fit2d(Br[[i, j], :2], Bq[[i, j], :2])
        c, s = math.cos(yaw), math.sin(yaw)
        pred = (np.array([[c, -s], [s, c]]) @ Br[:, :2].T).T + [x, y]
        inl = (np.linalg.norm(pred - Bq[:, :2], axis=1) < thr) & zres_ok
        k = int(inl.sum())
        if k > best_n:
            best_n, best = k, inl
    if best is None or best_n < 3:
        out["reason"] = "ransac_failed"; return out
    for _ in range(2):                            # refine on inliers, re-score
        x, y, yaw = _fit2d(Br[best, :2], Bq[best, :2])
        c, s = math.cos(yaw), math.sin(yaw)
        pred = (np.array([[c, -s], [s, c]]) @ Br[:, :2].T).T + [x, y]
        res = np.linalg.norm(pred - Bq[:, :2], axis=1)
        best = (res < thr) & zres_ok
    nin = int(best.sum())
    bins = np.unique(np.floor(pq[best] / [roi[0] / 4, roi[1] / 3]).astype(int), axis=0).shape[0] if nin else 0
    out.update(inliers=nin, inlier_ratio=nin / n, spatial_bins=int(bins),
               residual_median_m=float(np.median(res[best])) if nin else None,
               T=planar_T(x, y, yaw))
    if nin < min_inliers or nin / n < min_ratio:
        out["reason"] = "few_inliers"
    elif bins < min_bins:
        out["reason"] = "poor_spatial_coverage"
    else:
        out.update(accepted=True, reason="ok")
    return out


def prior_gate(pose_base, prior_base, sigma_xy, sigma_yaw, chi2=11.34):
    """3-DoF Mahalanobis test (chi2 0.99 for 3 dof = 11.34)."""
    dx = pose_base[0, 3] - prior_base[0, 3]; dy = pose_base[1, 3] - prior_base[1, 3]
    dyaw = wrap(yaw_of(pose_base) - yaw_of(prior_base))
    m = (dx * dx + dy * dy) / max(sigma_xy, 1e-3) ** 2 + dyaw * dyaw / max(sigma_yaw, 1e-3) ** 2
    return m <= chi2, m
