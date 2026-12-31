"""Offline replay of a saved RTAB-Map map through loop_core.LoopCore, as if it were being mapped.

Keyframes are fed in capture order; the "current graph" is the raw odometry pose of each node (Node.pose, before
any loop closure), so drift is like during live mapping. Each accepted link is compared with the final optimized
graph of the saved map: within 0.3 m / 5 deg = consistent, otherwise suspicious (likely false loop).
Read-only: the database is never modified.

usage (slam_benchmark venv, like localization_runtime/run.bash):
  python loop_core_eval.py maps/map-XXXX.db --mode crica [--propose-every 2] [--out runs/loop-eval-XXXX.json]
"""
import argparse, json, math, sqlite3, struct, subprocess, sys, tempfile, time, shutil, zlib
from pathlib import Path
import cv2, numpy as np

ROOT = Path(__file__).resolve().parent
NAV = ROOT.parent
sys.path.insert(0, str(ROOT))
from loop_core import LoopCore
import prior_registration as pr


def T(m): t = np.eye(4); t[:3] = np.asarray(m).reshape(3, 4); return t


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("db"); ap.add_argument("--mode", default="crica", choices=["crica", "proximity"])
    ap.add_argument("--propose-every", type=int, default=1, help="run candidate matching on every n-th keyframe (all are indexed)")
    ap.add_argument("--max-nodes", type=int, default=0); ap.add_argument("--out")
    a = ap.parse_args()
    db = sqlite3.connect(Path(a.db).resolve().as_uri() + "?mode=ro", uri=True)
    ao, bo = db.execute("select opt_ids,opt_poses from Admin").fetchone()
    # opt_ids / opt_poses: zlib-compressed cv::Mat data followed by rows, cols, type (int32 each)
    dec = lambda b, dt: np.frombuffer(zlib.decompress(bytes(b)[:-12]), dt)
    try:
        ids = dec(ao, "<i4").astype(int); P = dec(bo, "<f4").reshape(-1, 12)
    except zlib.error:                               # older layout without the trailing header
        ids = np.frombuffer(zlib.decompress(ao), "<i4").astype(int); P = np.frombuffer(zlib.decompress(bo), "<f4").reshape(-1, 12)
    opt = {int(i): T(p) for i, p in zip(ids, P)}
    odom = {i: T(np.frombuffer(p, "<f4")) for i, p in db.execute("select id,pose from Node")}
    stamp = dict(db.execute("select id,stamp from Node"))
    tmp = Path(tempfile.mkdtemp(prefix="loopeval_")); K = {}; B = {}
    for i, im, dep, cal in db.execute("select id,image,depth,calibration from Data order by id"):
        if i not in opt or not im or not dep or not cal: continue
        (tmp / f"{i}.jpg").write_bytes(im); (tmp / f"{i}.depth.bin").write_bytes(dep)
        h = struct.unpack("<11i", cal[:44])
        K[i] = np.frombuffer(cal, "<f8", count=9, offset=44).reshape(3, 3)
        B[i] = T(np.frombuffer(cal, "<f4", count=12, offset=44 + 8 * sum(h[6:10])))
    subprocess.run([str(NAV / "relocalization_benchmark/scripts/decode_depth"), str(tmp)], check=True, stdout=subprocess.DEVNULL)
    nodes = sorted(K)[:a.max_nodes or None]
    print(f"{a.db}: {len(nodes)} keyframes, mode {a.mode}", flush=True)

    core = LoopCore(mode=a.mode); core.verified_log = []; links = []; t0 = time.time(); t_match = 0.0
    for n, k in enumerate(nodes):
        core.add_keyframe(k, stamp[k], cv2.imread(str(tmp / f"{k}.jpg")), cv2.imread(str(tmp / f"{k}.depth.png"), -1), K[k], B[k])
        if n % a.propose_every: continue
        graph = {i: odom[i] for i in nodes[:n + 1]}
        t1 = time.time(); found = core.propose(k, graph); t_match += time.time() - t1
        for x in found:
            truth = np.linalg.inv(opt[x["j"]]) @ opt[x["k"]]; L = x["link"]
            ep = float(np.linalg.norm(L[:2, 3] - truth[:2, 3])); ey = math.degrees(abs(pr.wrap(pr.yaw_of(L) - pr.yaw_of(truth))))
            x.update(err_m=round(ep, 3), err_deg=round(ey, 2), consistent=ep < 0.3 and ey < 5.0,
                     gap_s=round(stamp[k] - stamp[x["j"]], 1), link=None)
            links.append(x)
        if n % 100 == 0:
            print(f"  {n}/{len(nodes)} links {len(links)} ({sum(l['consistent'] for l in links)} consistent) {time.time() - t0:.0f}s", flush=True)
    shutil.rmtree(tmp, ignore_errors=True)
    summary = dict(db=a.db, mode=a.mode, keyframes=len(nodes), propose_every=a.propose_every, seconds=round(time.time() - t0, 1),
                   match_seconds_per_keyframe=round(t_match / max(1, len(nodes[::a.propose_every])), 3), stats=core.stats)
    for src in ("proximity", "crica"):
        s = [l for l in links if l["source"] == src]
        summary[src] = dict(links=len(s), consistent=sum(l["consistent"] for l in s),
                            suspicious=[(l["j"], l["k"], l["err_m"], l["err_deg"]) for l in s if not l["consistent"]][:20])
    verified = []
    for x in core.verified_log:                      # all geometry-verified pairs, before the graph gate
        truth = np.linalg.inv(opt[x["j"]]) @ opt[x["k"]]; L = x.pop("link")
        x["err_m"] = float(np.linalg.norm(L[:2, 3] - truth[:2, 3])); x["err_deg"] = math.degrees(abs(pr.wrap(pr.yaw_of(L) - pr.yaw_of(truth))))
        x["true_dist_m"] = float(np.linalg.norm(truth[:2, 3])); x["consistent"] = x["err_m"] < 0.3 and x["err_deg"] < 5.0
        verified.append(x)
    passed = [x for x in verified if not x.get("rejected_by")]
    summary["verified_before_gate"] = {src: dict(n=len(v), consistent=sum(x["consistent"] for x in v),
                                                 consistent_within_gate=sum(x["consistent"] for x in v if x["graph_dpos"] <= (3.0 if src == "crica" else 1.0)),
                                                 n_within_gate=sum(x["graph_dpos"] <= (3.0 if src == "crica" else 1.0) for x in v))
                                       for src in ("proximity", "crica") for v in [[x for x in passed if x["source"] == src]]}
    summary["rejected_by_guards"] = {r: dict(n=len(v), would_be_consistent=sum(x["consistent"] for x in v))
                                     for r in ("floor_only", "ambiguous") for v in [[x for x in verified if x.get("rejected_by") == r]]}
    print(json.dumps(summary, ensure_ascii=False, indent=1))
    if a.out:
        json.dump(dict(summary=summary, links=links, verified=verified), open(a.out, "w"), ensure_ascii=False)


if __name__ == "__main__":
    main()
