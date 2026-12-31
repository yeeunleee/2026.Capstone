"""Remove obstacle speckles from a saved occupancy grid (pure numpy, no ROS) - shared by map_filter.py and brain/.

A speckle is a small 8-connected group of occupied cells (<= MAX_CELLS) sitting in open floor: of the cells within
RING cells around it, at least MIN_FREE are known free. Such blobs are depth noise from mapping; real small things
(chair legs, bins) are still seen live by the costmaps' depth layers, so dropping them from the static map is safe.
Wall-attached blobs and anything bigger are kept. Unknown (-1) cells are never touched.
"""
import numpy as np

OCCUPIED = 65          # same threshold as control_center/nav_view.py goal check and Nav2 trinary mapping
MAX_CELLS = 10         # 10 cells at 0.05 m = 0.025 m^2
RING = 2
MIN_FREE = 0.8


def speckle_mask(grid, max_cells=MAX_CELLS, ring=RING, min_free=MIN_FREE):
    """Boolean mask of speckle cells in an int8 occupancy grid (rows x cols, -1 unknown, 0..100)."""
    occ = grid >= OCCUPIED
    H, W = grid.shape
    seen = np.zeros_like(occ); out = np.zeros_like(occ)
    for r0, c0 in zip(*np.nonzero(occ)):
        if seen[r0, c0]: continue
        blob = [(r0, c0)]; seen[r0, c0] = True; k = 0; big = False
        while k < len(blob):
            r, c = blob[k]; k += 1
            for dr in (-1, 0, 1):
                for dc in (-1, 0, 1):
                    rr, cc = r + dr, c + dc
                    if 0 <= rr < H and 0 <= cc < W and occ[rr, cc] and not seen[rr, cc]:
                        seen[rr, cc] = True; blob.append((rr, cc))
            if len(blob) > max_cells: big = True     # keep flooding so the whole wall is marked seen, but stop judging
        if big: continue
        rs = [p[0] for p in blob]; cs = [p[1] for p in blob]
        a, b = max(min(rs) - ring, 0), min(max(rs) + ring + 1, H); c, d = max(min(cs) - ring, 0), min(max(cs) + ring + 1, W)
        win = grid[a:b, c:d]; mine = np.zeros(win.shape, bool)
        for r, cc in blob: mine[r - a, cc - c] = True
        around = win[~mine]
        if around.size and (around == 0).mean() >= min_free:
            for r, cc in blob: out[r, cc] = True
    return out


def clean(grid, **kw):
    """Copy of grid with speckles set to free (0), plus the number of cells removed."""
    m = speckle_mask(grid, **kw); g = grid.copy(); g[m] = 0
    return g, int(m.sum())
