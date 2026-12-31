"""Loop-closure candidate search + verification for RTAB-Map mapping, independent of ROS.

Used by loop_assist.py (online, add_link into a live RTAB-Map) and loop_core_eval.py (offline replay of a saved
map). RTAB-Map's own BoW loop detection keeps running; this only proposes extra links.

mode="proximity": earlier keyframes that are near in the current graph and face a similar way (loop_augment logic).
mode="crica":     the proximity candidates plus a global CricaVPR retrieval (top-k over all earlier keyframes),
                  so loops are also found when drift has moved the revisit out of the proximity window.
Every candidate is matched with EfficientLoFTR (opt FP16, gripper masked) and registered in x/y/yaw with both
depths (localization_runtime/prior_registration.planar_register). Retrieval-only candidates (not near in the graph)
must pass stricter geometry because repeated corridor segments look alike, and get a wider graph gate because the
drift they are meant to fix can be large; RTAB-Map still rejects links that break the optimization.
"""
import math, sys, time
from pathlib import Path
import numpy as np, cv2

ROOT = Path(__file__).resolve().parent
NAV = ROOT.parent
sys.path[:0] = [str(NAV / "localization_runtime"), str(NAV / "relocalization_benchmark/scripts"), str(ROOT)]
import prior_registration as pr
from wrist_mask import gripper_mask

DEFAULTS = dict(
    mode="crica",
    radius=1.5, max_heading_deg=45.0, gap_s=20.0, per_node=3,           # proximity candidates
    min_inliers=40, min_ratio=0.2, gate_m=1.0, gate_deg=15.0,           # proximity verification / graph gate
    crica_top_k=5, crica_min_score=0.0, crica_anchor_gap_s=3.0,         # retrieval
    # stricter geometry for retrieval-only pairs. Tuned on map v3 (offline replay, raw odometry as the graph):
    # true loops had inliers p10 534 / ratio p10 0.51 / residual p90 2.2 cm and graph offsets of 3-4 m, 6-17 deg (drift);
    # false ones inliers p90 390 / ratio 0.39 / residual 3.1 cm and were mostly other corridors 15+ m away.
    # inliers>=300, ratio>=0.4, residual<=3 cm, gate 5 m / 30 deg gave 156/156 correct; these values keep a margin.
    crica_min_inliers=400, crica_min_ratio=0.45, crica_min_bins=4, crica_max_residual_m=0.025,
    crica_gate_m=5.0, crica_gate_deg=30.0,
    max_keyframes=6000, crica_roi_rows=352,
    # corridor aliasing guards (applied to every candidate): a long corridor looks almost the same 1-4 m further on,
    # far points (corridor end) and the periodic floor tiles let the registration slide along the corridor.
    near_max_m=3.0,                     # register with depth <= 3 m only, so nearby objects fix the position
    struct_min_height_m=0.15, min_struct_inliers=12,   # inliers above the floor (walls, doors, objects), not tiles only
    ambiguity_ratio=0.6, ambiguity_min_shift_m=0.5,    # reject if the leftover matches support another solution
)


class LoopCore:
    def __init__(self, **params):
        self.p = {**DEFAULTS, **{k: v for k, v in params.items() if k in DEFAULTS}}
        if self.p["mode"] not in ("proximity", "crica"):
            raise ValueError("mode must be proximity or crica")
        self.verified_log = None     # set to [] to record every geometry-verified pair (offline evaluation)
        self.keyframes = {}          # nid -> dict(stamp, jpg, png, K, B)
        self.linked = set()          # (j, k) pairs already proposed
        self.stats = dict(mode=self.p["mode"], keyframes=0, checked_pairs=0, accepted=0, accepted_crica_only=0,
                          skipped_backlog=0, encoded=0, anchors=0, rejected={})
        self.mask = gripper_mask(640, 480)
        from bench_models import Efficient
        self.matcher = Efficient(opt=True)
        w = np.zeros((480, 640, 3), np.uint8); self.matcher.match(w, w)
        self.crica = None
        if self.p["mode"] == "crica":
            from bench_models import Crica
            self.crica = Crica(); self.anchor_ids = []; self.pending = []
            self.vec_ids = []; self.vecs = np.zeros((0, 1), np.float16)

    # ---------------------------------------------------------------- keyframes
    def add_keyframe(self, nid, stamp, image_bgr, depth_u16, K, B):
        if nid in self.keyframes: return
        im = image_bgr.copy(); im[self.mask] = 0
        self.keyframes[nid] = dict(stamp=float(stamp), jpg=cv2.imencode(".jpg", im, [cv2.IMWRITE_JPEG_QUALITY, 92])[1].tobytes(),
                                   png=cv2.imencode(".png", depth_u16)[1].tobytes(), K=np.asarray(K, float), B=np.asarray(B, float))
        if len(self.keyframes) > self.p["max_keyframes"]: self.keyframes.pop(min(self.keyframes))
        self.stats["keyframes"] = len(self.keyframes)
        if self.crica is not None: self._index(nid)

    def _decode(self, nid):
        kf = self.keyframes[nid]
        return cv2.imdecode(np.frombuffer(kf["jpg"], np.uint8), 1), cv2.imdecode(np.frombuffer(kf["png"], np.uint8), -1)

    def _roi(self, nid):
        return self._decode(nid)[0][:self.p["crica_roi_rows"]]

    def _index(self, nid):
        """Encode one keyframe for retrieval; anchors are the first 8 keyframes spaced >= crica_anchor_gap_s."""
        if len(self.anchor_ids) < 8:
            last = self.keyframes[self.anchor_ids[-1]]["stamp"] if self.anchor_ids else -1e9
            if self.keyframes[nid]["stamp"] - last >= self.p["crica_anchor_gap_s"]: self.anchor_ids.append(nid)
            self.pending.append(nid); self.stats["anchors"] = len(self.anchor_ids)
            if len(self.anchor_ids) < 8: return
            self.crica.anchors = self.crica.tokens([self._roi(i) for i in self.anchor_ids])
            todo, self.pending = self.pending, []
        else:
            todo = [nid]
        for s in range(0, len(todo), 4):
            ids = [i for i in todo[s:s + 4] if i in self.keyframes]
            if not ids: continue
            v = self.crica.encode(self.crica.tokens([self._roi(i) for i in ids])).cpu().numpy().astype(np.float16)
            self.vecs = v if self.vecs.shape[1] != v.shape[1] else np.concatenate([self.vecs, v])
            self.vec_ids += ids
        self.stats["encoded"] = len(self.vec_ids)

    # ---------------------------------------------------------------- candidates
    def _proximity(self, k, graph):
        Tk = graph[k]; tk = self.keyframes[k]["stamp"]; maxh = math.radians(self.p["max_heading_deg"]); out = []
        for j, kf in self.keyframes.items():
            if j == k or j not in graph or tk - kf["stamp"] < self.p["gap_s"]: continue
            d = float(np.linalg.norm(graph[j][:2, 3] - Tk[:2, 3])); dh = abs(pr.wrap(pr.yaw_of(graph[j]) - pr.yaw_of(Tk)))
            if d < self.p["radius"] and dh < maxh: out.append((d / self.p["radius"] + dh / maxh, j))
        return [j for _, j in sorted(out)[:self.p["per_node"]]]

    def _retrieval(self, k):
        if self.crica is None or k not in self.vec_ids: return []
        tk = self.keyframes[k]["stamp"]; q = self.vecs[self.vec_ids.index(k)].astype(np.float32)
        ok = np.array([j in self.keyframes and tk - self.keyframes[j]["stamp"] >= self.p["gap_s"] for j in self.vec_ids])
        if not ok.any(): return []
        scores = self.vecs.astype(np.float32) @ q; scores[~ok] = -np.inf
        order = np.argsort(-scores)[:self.p["crica_top_k"]]
        return [self.vec_ids[i] for i in order if np.isfinite(scores[i]) and scores[i] >= self.p["crica_min_score"]]

    def candidates(self, k, graph):
        near = self._proximity(k, graph) if k in graph else []
        far = [j for j in self._retrieval(k) if j not in near]
        return [(j, "proximity") for j in near] + [(j, "crica") for j in far]

    # ---------------------------------------------------------------- verification
    def propose(self, k, graph, skip_matching=False):
        """Verified links for keyframe k as dicts: j, k, link (base_j -> base_k), s_xy, s_yaw, source, inliers, ratio."""
        if k not in self.keyframes or k not in graph: return []
        if skip_matching:
            self.stats["skipped_backlog"] += 1; return []
        out = []; imk, dk = self._decode(k); kk = self.keyframes[k]
        for j, src in self.candidates(k, graph):
            if (j, k) in self.linked or j not in graph: continue
            imj, dj = self._decode(j); kj = self.keyframes[j]
            p0, p1, _ = self.matcher.match(imj, imk)
            # In crica mode every candidate gets the strict geometry: on map v6 (large drift) graph-near candidates verified
            # with the loose thresholds were all wrong (0/25). The proximity mode keeps the original loop_augment thresholds.
            strict = self.p["mode"] == "crica"
            g = self.verify(p0, p1, dj, dk, kj, kk, strict)
            self.stats["checked_pairs"] += 1
            if not g["accepted"]:
                if self.verified_log is not None and g["reason"] in ("floor_only", "ambiguous"):
                    self.verified_log.append(dict(j=j, k=k, source=src, link=np.linalg.inv(g["T"]), rejected_by=g["reason"],
                                                  inliers=g["inliers"], struct=g.get("struct_inliers"), alt_shift=g.get("alt_shift_m")))
                self._reject(src + ":" + g["reason"]); continue
            link = np.linalg.inv(g["T"]); rel = np.linalg.inv(graph[j]) @ graph[k]
            dpos = float(np.linalg.norm(link[:2, 3] - rel[:2, 3])); dyaw = math.degrees(abs(pr.wrap(pr.yaw_of(link) - pr.yaw_of(rel))))
            if self.verified_log is not None:            # offline analysis: every geometry-verified pair, before the graph gate
                self.verified_log.append(dict(j=j, k=k, source=src, link=link, inliers=g["inliers"], ratio=g["inlier_ratio"],
                                              bins=g["spatial_bins"], residual=g["residual_median_m"], graph_dpos=dpos, graph_dyaw=dyaw,
                                              struct=g.get("struct_inliers"), alt_inliers=g.get("alt_inliers"), alt_shift=g.get("alt_shift_m")))
            far = src == "crica"                          # retrieval-only: drift may be large, so the wider graph gate
            gm, gd = (self.p["crica_gate_m"], self.p["crica_gate_deg"]) if far else (self.p["gate_m"], self.p["gate_deg"])
            if dpos > gm or dyaw > gd:
                self._reject(src + ":graph_gate"); continue
            self.linked.add((j, k)); self.stats["accepted"] += 1; self.stats["accepted_crica_only"] += far
            out.append(dict(j=j, k=k, link=link, s_xy=max(0.03, 1.5 * (g["residual_median_m"] or 0.03)), s_yaw=0.02,
                            source=src, inliers=g["inliers"], ratio=round(g["inlier_ratio"], 3), graph_dpos=dpos, graph_dyaw=dyaw))
        return out

    def verify(self, p0, p1, dj, dk, kj, kk, strict):
        """planar_register on near-range depth, then the structure and ambiguity guards. Returns the registration dict."""
        near = int(self.p["near_max_m"] * 1000)
        dj = np.where(dj > near, 0, dj).astype(np.uint16); dk = np.where(dk > near, 0, dk).astype(np.uint16)
        reg = lambda a, b, **kw: pr.planar_register(a, b, dj, dk, kj["K"], kk["K"], kj["B"], kk["B"], **kw)
        g = reg(p0, p1, min_inliers=self.p["crica_min_inliers" if strict else "min_inliers"],
                min_ratio=self.p["crica_min_ratio" if strict else "min_ratio"], min_bins=self.p["crica_min_bins"] if strict else 3)
        if not g["accepted"]: return g
        if strict and (g["residual_median_m"] or 1.0) > self.p["crica_max_residual_m"]:
            g.update(accepted=False, reason="high_residual"); return g
        inl, height = self._inliers(p0, p1, dj, dk, kj, kk, g["T"])
        g["struct_inliers"] = int((height[inl] > self.p["struct_min_height_m"]).sum())
        if g["struct_inliers"] < self.p["min_struct_inliers"]:
            g.update(accepted=False, reason="floor_only"); return g
        rest = ~inl
        if rest.sum() >= 8:                           # second hypothesis from the matches the first one did not explain
            g2 = reg(p0[rest], p1[rest], min_inliers=3, min_ratio=0.0, min_bins=1)
            if g2.get("T") is not None and g2.get("inliers", 0) >= self.p["ambiguity_ratio"] * g["inliers"]:
                shift = float(np.linalg.norm(g2["T"][:2, 3] - g["T"][:2, 3]))
                g.update(alt_inliers=g2["inliers"], alt_shift_m=round(shift, 2))
                if shift > self.p["ambiguity_min_shift_m"]:
                    g.update(accepted=False, reason="ambiguous")
        return g

    @staticmethod
    def _inliers(p0, p1, dj, dk, kj, kk, T):
        """Inlier mask of the planar solution T (same rule as planar_register) and each match's height above the floor."""
        Xr, okr, _ = pr.backproject(p0, dj, kj["K"]); Xq, okq, zq = pr.backproject(p1, dk, kk["K"])
        Br = Xr @ kj["B"][:3, :3].T + kj["B"][:3, 3]; Bq = Xq @ kk["B"][:3, :3].T + kk["B"][:3, 3]
        pred = Br @ T[:3, :3].T + T[:3, 3]; thr = 0.04 + 0.03 * zq; ok = okr & okq
        inl = ok & (np.linalg.norm(pred[:, :2] - Bq[:, :2], axis=1) < thr) & (np.abs(Br[:, 2] - Bq[:, 2]) < 2 * thr)
        floor = np.percentile(Br[ok, 2], 10) if ok.any() else 0.0
        return inl, Br[:, 2] - floor

    def _reject(self, reason):
        self.stats["rejected"][reason] = self.stats["rejected"].get(reason, 0) + 1
