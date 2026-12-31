"""Optional YOLO + floor-depth candidate fusion. Default mode 'depth' leaves find_depth_candidates() untouched.

Mode is read from detection_skill/config/depth_fusion.json: "depth" | "shadow" | "fused"; a missing or broken file
means 'depth'. 'shadow' computes the fused result and only logs it (ShadowLog); the mission keeps the depth result. In 'fused' mode the depth candidates are kept as they are (fusion never removes one) and
YOLO boxes from /perception/annotated_rgb/meta (same RGB stamp family, aligned depth has the colour pixel grid) add:

  * a class name on a depth candidate that a YOLO box covers (source 'both');
  * YOLO-only candidates that depth missed, accepted only with geometric support:
      - 'yolo_mask': points inside the box rise above the floor with a relaxed threshold (a box says where to look,
        so 10 mm instead of 18 mm, on at least a quarter of the box), e.g. low or partly seen objects;
      - 'yolo_holes': the box is mostly depth holes (dark / shiny objects); position = bottom-centre ray on the floor;
      - 'yolo_flat': the floor inside the box is flat and the class is a flat one (paper, bag, mask);
    a box over flat, well measured floor with any other class is treated as a false positive and dropped.

Pure numpy/cv2; no ROS. The candidate dicts keep the find_depth_candidates schema (box, center_base_m, distance_m)
plus 'source', 'semantic', 'score', so existing consumers work unchanged.
"""
import json
import os
import time
from collections import Counter, deque
from pathlib import Path

import numpy as np

from depth_candidates import floor_heights, in_floor_search_area, project_depth

CONFIG = Path(__file__).resolve().parents[1] / 'config' / 'depth_fusion.json'
LOG_DIR = Path(__file__).resolve().parents[1] / 'runs' / 'depth-fusion'
MODES = ('depth', 'shadow', 'fused')
DEFAULTS = dict(
    mode='depth',
    min_score=0.35,             # YOLO score to label a depth candidate
    min_score_yolo_only=0.50,   # YOLO score to add a candidate depth did not find
    min_score_flat=0.60,        # ... and for a flat class seen only by YOLO
    match_expand=0.15,          # grow the YOLO box by this fraction when testing a depth candidate centre
    match_max_m=0.30,           # ... and the YOLO-only position must be this far from any depth candidate
    stamp_tol_s=0.12,           # YOLO frame vs depth frame
    relaxed_height_m=0.010,     # inside a YOLO box: min height above floor (also >= relaxed_k * depth^2)
    relaxed_k=0.004,
    min_mask_fraction=0.25,     # ... and this share of the valid inner-box pixels must rise above it
    max_height_m=0.35,
    min_mask_points=10,
    hole_fraction=0.40,         # box mostly invalid depth -> use the floor-contact ray
    flat_floor_fraction=0.80,   # box mostly floor-height points -> flat
    flat_classes=['paper', 'plastic bag', 'face mask', 'wallet', 'cell phone', 'keys'],
    max_span_m=0.50,
)


def load_config(path=CONFIG):
    cfg = dict(DEFAULTS)
    try:
        data = json.loads(Path(path).read_text(encoding='utf-8'))
        if isinstance(data, dict):
            cfg.update({k: v for k, v in data.items() if k in DEFAULTS})
    except (OSError, ValueError):
        pass
    if cfg['mode'] not in MODES:
        cfg['mode'] = 'depth'
    return cfg


def parse_meta(text):
    """/perception/annotated_rgb/meta JSON -> (stamp_s, [(label, score, (x0, y0, x1, y1) normalised)]) or None."""
    try:
        d = json.loads(text)
        stamp = float(d['stamp'])
        rows = []
        for o in d.get('objects', []):
            x, y, w, h = (float(v) for v in o['bbox'])
            score = float(o['score'])
            if w > 0 and h > 0 and 0 <= score <= 1:
                rows.append((str(o.get('label') or 'object'), score, (x, y, x + w, y + h)))
        return stamp, rows
    except (ValueError, KeyError, TypeError):
        return None


class MetaBuffer:
    """Recent YOLO frames; nearest() picks the one closest in time to a depth frame."""
    def __init__(self, size=16):
        self.items = deque(maxlen=size)

    def add(self, text):
        parsed = parse_meta(text)
        if parsed is not None:
            self.items.append(parsed)
        return parsed is not None

    def nearest(self, stamp_s, tol):
        best = min(self.items, key=lambda it: abs(it[0] - stamp_s), default=None)
        return best[1] if best is not None and abs(best[0] - stamp_s) <= tol else None


def _floor_offset(z, heights, valid):
    sel = valid & np.isfinite(heights) & (np.abs(heights) < .02)
    return float(np.median((z - heights)[sel])) if np.count_nonzero(sel) > 50 else 0.


def _ray_floor(u, v, intrinsics, base_from_camera, floor_z):
    ray = np.linalg.solve(intrinsics.astype(np.float64), [u, v, 1.])
    T = np.asarray(base_from_camera, np.float64)
    d = T[:3, :3] @ ray
    o = T[:3, 3]
    if d[2] >= -1e-6:
        return None
    s = (floor_z - o[2]) / d[2]
    return o + s * d if s > 0 else None


def fuse(candidates, detections, depth, intrinsics, base_from_camera, *, recheck_target=None, cfg=None):
    """Return fused candidates. candidates=None (no floor) stays None; detections=None returns candidates as-is."""
    if candidates is None or not detections:
        return candidates
    cfg = cfg or DEFAULTS
    depth = np.asarray(depth, np.float32)
    H, W = depth.shape
    out = [dict(c, source='depth') for c in candidates]
    dets = sorted(((l, s, b) for l, s, b in detections if s >= cfg['min_score']), key=lambda r: -r[1])
    if not dets:
        return out
    x, y, z = project_depth(depth, intrinsics, base_from_camera)
    valid = depth > 0
    heights = floor_heights(x, y, z, valid & in_floor_search_area(x, y))
    if heights is None:
        return out
    floor_z = _floor_offset(z, heights, valid)
    flat = set(cfg['flat_classes'])

    for label, score, (nx0, ny0, nx1, ny1) in dets:
        x0, y0, x1, y1 = nx0 * W, ny0 * H, nx1 * W, ny1 * H
        ex, ey = (x1 - x0) * cfg['match_expand'], (y1 - y0) * cfg['match_expand']
        # every depth candidate whose centre the box covers gets the label (one object can split into two
        # depth components); boxes are visited by score, so a candidate keeps its best label
        hits = [c for c in out if x0 - ex <= c['box'][0] + c['box'][2] / 2 <= x1 + ex
                and y0 - ey <= c['box'][1] + c['box'][3] / 2 <= y1 + ey]
        for c in hits:
            if c['source'] == 'depth':
                c.update(source='both', semantic=label, score=round(score, 3))
        if hits:
            continue
        if score < cfg['min_score_yolo_only']:
            continue
        touches = x0 <= 1 or y0 <= 1 or x1 >= W - 1 or y1 >= H - 1
        if recheck_target is None and touches:
            continue
        # inner box (trim 10 %) to keep the floor around the object out
        u0, v0 = int(max(0, x0 + .1 * (x1 - x0))), int(max(0, y0 + .1 * (y1 - y0)))
        u1, v1 = int(min(W, x1 - .1 * (x1 - x0))), int(min(H, y1 - .1 * (y1 - y0)))
        if u1 - u0 < 2 or v1 - v0 < 2:
            continue
        roi = np.s_[v0:v1, u0:u1]
        d_roi, h_roi, ok = depth[roi], heights[roi], valid[roi]
        thr = np.maximum(cfg['relaxed_height_m'], cfg['relaxed_k'] * d_roi ** 2)
        above = ok & (h_roi > thr) & (h_roi < cfg['max_height_m'])
        holes = 1. - float(np.mean(ok))
        point = how = None
        n_ok = np.count_nonzero(ok)
        if (np.count_nonzero(above) >= cfg['min_mask_points'] and n_ok
                and np.count_nonzero(above) >= cfg['min_mask_fraction'] * n_ok):
            pts = np.column_stack([a[roi][above] for a in (x, y, z)])
            if np.ptp(pts[:, :2], axis=0).max() <= cfg['max_span_m']:
                point, how = np.median(pts, axis=0), 'yolo_mask'
        elif holes >= cfg['hole_fraction']:
            point, how = _ray_floor((x0 + x1) / 2, y1 - .05 * (y1 - y0), intrinsics, base_from_camera, floor_z), 'yolo_holes'
        elif n_ok and np.mean(np.abs(h_roi[ok]) < .015) >= cfg['flat_floor_fraction']:
            if label in flat and score >= cfg['min_score_flat']:
                point, how = _ray_floor((x0 + x1) / 2, (y0 + y1) / 2, intrinsics, base_from_camera, floor_z), 'yolo_flat'
            # else: flat, well measured floor under a non-flat class -> false positive, drop
        if point is None:
            continue
        point = np.asarray(point, float)
        if not in_floor_search_area(point[0], point[1]):
            continue
        if any(np.hypot(*(np.asarray(c['center_base_m'][:2]) - point[:2])) < cfg['match_max_m'] for c in out):
            continue
        out.append(dict(box=[int(x0), int(y0), int(x1 - x0), int(y1 - y0)], center_base_m=point.tolist(),
                        distance_m=round(float(np.hypot(point[0], point[1])), 2), source='yolo', support=how,
                        semantic=label, score=round(score, 3)))
    return sorted(out, key=lambda r: r['distance_m'])[:16]


def _brief(c):
    r = dict(box=c['box'], xy=[round(float(v), 3) for v in c['center_base_m'][:2]], d=c['distance_m'])
    for k in ('source', 'support', 'semantic', 'score', 'trimmed_edges'):
        if c.get(k) is not None:
            r[k] = c[k]
    return r


class ShadowLog:
    """One JSON line per depth frame that had a YOLO frame within tolerance: what depth gave, what fusion would add.
    Frames without YOLO are only counted (one 'skips' line every 30 s). Never raises; stops at max_bytes."""
    def __init__(self, folder=LOG_DIR, max_bytes=100 * 1024 * 1024, clock=time.time):
        self.folder, self.max_bytes, self.clock = Path(folder), max_bytes, clock
        self.path = self.f = None; self.bytes = 0; self.dead = False
        self.skips = Counter(); self.last_skips = clock()

    def _write(self, rec):
        if self.dead:
            return
        try:
            if self.f is None:
                self.folder.mkdir(parents=True, exist_ok=True)
                self.path = self.folder / f"fusion-{time.strftime('%Y%m%d-%H%M%S')}-{os.getpid()}.jsonl"
                self.f = open(self.path, 'a', encoding='utf-8', buffering=1)
            line = json.dumps(rec, ensure_ascii=False, default=lambda o: o.tolist() if hasattr(o, 'tolist') else str(o)) + '\n'
            if self.bytes + len(line) > self.max_bytes:
                self.f.write('{"event":"size_cap"}\n'); self.f.close(); self.dead = True; return
            self.f.write(line); self.bytes += len(line)
        except Exception:
            self.dead = True

    def record(self, stamp_ns, context, depth_candidates, fused, detections, buffered=0):
        now = self.clock()
        if detections is None:
            self.skips['no_yolo_frame' if buffered else 'no_yolo_input'] += 1
        elif depth_candidates is None:
            self.skips['no_floor'] += 1
        else:
            added = [c for c in fused if c.get('source') == 'yolo']
            labelled = [c for c in fused if c.get('source') == 'both']
            self._write(dict(t=round(now, 3), stamp_ns=int(stamp_ns), context=context,
                             yolo=[dict(label=l, score=round(sc, 3), bbox=[round(v, 4) for v in b]) for l, sc, b in detections],
                             depth=[_brief(c) for c in depth_candidates], labelled=len(labelled),
                             added=[_brief(c) for c in added], fused=[_brief(c) for c in fused]))
        self._flush_skips(now)

    def _flush_skips(self, now):
        if now - self.last_skips >= 30 and self.skips:
            self._write(dict(t=round(now, 3), event='skips', counts=dict(self.skips))); self.skips.clear(); self.last_skips = now

    # 2026-12-08: per-frame mission diagnostics (independent of YOLO), so 'why did it drive past the cup' can be answered.
    def mission_frame(self, stamp_ns, pose, candidates, rows, decision, reason=''):
        """One line per mission depth frame: robot map pose, depth candidates (base + map xy) and what observe() returned
        (False = input rejected (age / paused / mode), None = no stop, dict = the candidate the mission engaged)."""
        try:
            self._mission_frame(stamp_ns, pose, candidates, rows, decision, reason)
        except Exception:
            pass

    def _mission_frame(self, stamp_ns, pose, candidates, rows, decision, reason):
        rec = dict(t=round(self.clock(), 3), event='mission_frame', stamp_ns=int(stamp_ns), reason=reason or None,
                   pose=None if pose is None else [round(float(v), 3) for v in pose],
                   n=None if candidates is None else len(candidates))
        if candidates:
            rec['cands'] = [dict(_brief(c), map=[round(r['x'], 3), round(r['y'], 3)]) for c, r in zip(candidates, rows)] if rows                 else [_brief(c) for c in candidates]
        rec['decision'] = decision if decision in (False, None) else {k: decision.get(k) for k in ('candidate_index', 'x', 'y')}             if isinstance(decision, dict) else str(decision)
        self._write(rec)

    def approach_frame(self, stamp_ns, report, candidates):
        """Recheck / approach frames (camera may be lowered): the status the mission saw and the raw candidates."""
        try:
            self._approach_frame(stamp_ns, report, candidates)
        except Exception:
            pass

    def _approach_frame(self, stamp_ns, report, candidates):
        keep = ('status', 'distance_m', 'expected_forward_m', 'pixel', 'candidate_index', 'candidate_xy', 'floor_visible',
                'trimmed_edges', 'camera_tf_synced')
        self._write(dict(t=round(self.clock(), 3), event='approach_frame', stamp_ns=int(stamp_ns),
                         report={k: report.get(k) for k in keep if k in report},
                         n=None if candidates is None else len(candidates),
                         cands=[_brief(c) for c in candidates or []]))
