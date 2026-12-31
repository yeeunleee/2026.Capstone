"""Independent-view RGB-D consistency for a fixed CAD hand-eye transform.

Run with rgbd_capture/.venv/bin/python. Does not connect to hardware or fit
any pose, hand-eye transform, ICP alignment, or image homography.
"""
from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path
import sys

import cv2
import numpy as np
from scipy.spatial import cKDTree
from scipy.spatial.transform import Rotation

WORKSPACE = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(WORKSPACE / 'rgbd_capture/src'))
from capstone_grasp.geometry import PiperModel, transform
from capstone_grasp.perception import Snapshot


def stats(values):
    a = np.asarray(values, float)
    if not a.size:
        return None
    return dict(count=len(a), rms=float(np.sqrt(np.mean(a*a))),
                median=float(np.median(a)), p95=float(np.percentile(a, 95)))


def feature_depth(snapshot, pixel, tree):
    indices = tree.query_ball_point(pixel, 2.0)
    if len(indices) < 3:
        return None
    z = snapshot.xyz[indices, 2]
    z = z[(z > .15) & (z < 1.5)]
    if len(z) < 3 or np.ptp(z) > .015:
        return None  # missing depth / depth discontinuity; independent of hand-eye residual
    i = snapshot.meta['color_intrinsics']
    if np.any(np.asarray(i['coeffs']) != 0):
        raise ValueError('This checker requires the recorded zero-distortion color profile')
    return np.array([(pixel[0]-i['ppx'])/i['fx'],
                     (pixel[1]-i['ppy'])/i['fy'], 1.]) * np.median(z)


def project(point, intr):
    return np.array([intr['fx']*point[0]/point[2]+intr['ppx'],
                     intr['fy']*point[1]/point[2]+intr['ppy']])


def load_scene(path, model, handeye, digest):
    snap = Snapshot.load(path/'snapshot.npz')
    record = json.loads((path/'comparison.json').read_text())
    if record['handeye_sha256'] != digest:
        raise ValueError(f'{path.name}: a different calibration was used')
    if snap.meta['camera_serial'] != handeye['camera_serial'] or snap.meta.get('synthetic'):
        raise ValueError(f'{path.name}: camera identity/synthetic input mismatch')
    if not snap.meta.get('robot_stationary') or snap.meta.get('q_capture') is None:
        raise ValueError(f'{path.name}: stationary robot feedback is required')
    if np.any(record.get('joint_offsets_rad', [0.]*6)):
        raise ValueError(f'{path.name}: unexpected joint offsets')
    q = np.asarray(snap.meta['q_capture'])
    T_B_E = model.fk(q)
    T_B_C = T_B_E @ transform(handeye['T_E_C'])
    if not np.allclose(T_B_C, record['T_B_C'], atol=1e-8):
        raise ValueError(f'{path.name}: saved and recomputed camera poses differ')
    mask = np.full(snap.rgb.shape[:2], 255, np.uint8)
    # The gripper occupies the bottom of the reference view. Exclude this
    # camera-attached region from all frames, without using predicted errors.
    mask[int(.8*mask.shape[0]):] = 0
    detector = cv2.SIFT_create(nfeatures=3000)
    keys, descriptors = detector.detectAndCompute(cv2.cvtColor(snap.rgb, cv2.COLOR_RGB2GRAY), mask)
    return dict(name=path.name, path=path, snapshot=snap, q=q, T_B_E=T_B_E,
                T_B_C=T_B_C, keys=keys, descriptors=descriptors, tree=cKDTree(snap.uv))


def mutual_matches(a, b):
    if a['descriptors'] is None or b['descriptors'] is None:
        return []
    bf = cv2.BFMatcher(cv2.NORM_L2)
    def ratios(first, second):
        out = {}
        for matches in bf.knnMatch(first, second, k=2):
            if len(matches) == 2 and matches[0].distance < .70*matches[1].distance:
                m = matches[0]
                out[m.queryIdx] = m.trainIdx
        return out
    forward = ratios(a['descriptors'], b['descriptors'])
    reverse = ratios(b['descriptors'], a['descriptors'])
    return [(i,j) for i,j in forward.items() if reverse.get(j) == i]


def compare(a, b):
    relative = np.linalg.inv(b['T_B_C']) @ a['T_B_C']
    reverse = np.linalg.inv(relative)
    matches = mutual_matches(a,b)
    errors, distances, detail = [], [], []
    rejected = dict(depth_missing_or_discontinuous=0, behind_predicted_camera=0)
    for i,j in matches:
        uv1, uv2 = np.array(a['keys'][i].pt), np.array(b['keys'][j].pt)
        p1 = feature_depth(a['snapshot'],uv1,a['tree'])
        p2 = feature_depth(b['snapshot'],uv2,b['tree'])
        if p1 is None or p2 is None:
            rejected['depth_missing_or_discontinuous'] += 1
            continue
        pred2 = relative[:3,:3] @ p1 + relative[:3,3]
        pred1 = reverse[:3,:3] @ p2 + reverse[:3,3]
        if min(pred1[2],pred2[2]) <= 0:
            rejected['behind_predicted_camera'] += 1
            continue
        projected2 = project(pred2,b['snapshot'].meta['color_intrinsics'])
        projected1 = project(pred1,a['snapshot'].meta['color_intrinsics'])
        e12, e21 = float(np.linalg.norm(projected2-uv2)),float(np.linalg.norm(projected1-uv1))
        errors.extend([e12,e21])
        error3d = float(np.linalg.norm(pred2-p2)*1000)
        distances.append(error3d)
        detail.append(dict(uv_reference=uv1.tolist(),uv_observed=uv2.tolist(),
            uv_predicted=projected2.tolist(),forward_error_px=e12,reverse_error_px=e21,
            displacement_mm=error3d))
    delta = np.linalg.inv(a['T_B_E']) @ b['T_B_E']
    rotvec = Rotation.from_matrix(delta[:3,:3]).as_rotvec()
    angle = float(np.rad2deg(np.linalg.norm(rotvec)))
    translation = float(np.linalg.norm(delta[:3,3])*1000)
    return dict(reference=a['name'],current=b['name'],
                joint_change_max_deg=float(np.max(np.abs(a['q']-b['q']))*180/np.pi),
                flange_translation_mm=translation,flange_rotation_deg=angle,
                rotation_vector_base_rad=(a['T_B_E'][:3,:3] @ rotvec).tolist(),
                pose_changed=angle>=2 or translation>=10,
                descriptor_matches=len(matches),valid_3d_matches=len(detail),rejected=rejected,
                symmetric_reprojection_px=stats(errors),matched_point_displacement_mm=stats(distances),
                correspondences=detail), errors, distances


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--run-dir',type=Path,required=True)
    parser.add_argument('--handeye',type=Path,required=True)
    parser.add_argument('--out',type=Path)
    args=parser.parse_args()
    out=args.out or args.run_dir/'quality'
    out.mkdir(parents=True,exist_ok=True)
    raw=args.handeye.read_bytes()
    handeye=json.loads(raw)
    digest=hashlib.sha256(raw).hexdigest()
    model=PiperModel(WORKSPACE/'rgbd_capture/models/piper_mdh.json')
    if model.digest!=handeye['model_sha256']:
        raise ValueError('Robot model hash mismatch')
    # Same display-only limit handling as the inspection viewer. No clamping,
    # offset fitting, or change to planning/execution limits.
    model.limits=np.tile([-2*np.pi,2*np.pi],(6,1))
    scenes=[load_scene(p,model,handeye,digest) for p in sorted(args.run_dir.glob('scene-*'))
            if (p/'comparison.json').exists()]
    representatives=[]
    for scene in scenes:
        if all(np.max(np.abs(scene['q']-s['q']))>np.deg2rad(2) for s in representatives):
            representatives.append(scene)
    representative_names={s['name'] for s in representatives}
    pairs, px, mm, baseline_px, baseline_mm = [], [], [], [], []
    axes=[]
    for i,a in enumerate(scenes):
        for b in scenes[i+1:]:
            pair, ep, em = compare(a,b)
            pair['included_in_summary']=(pair['pose_changed'] and a['name'] in representative_names
                                         and b['name'] in representative_names)
            pairs.append(pair)
            if pair['included_in_summary']:
                px.extend(ep);mm.extend(em)
                if pair['flange_rotation_deg']>=5 and pair['valid_3d_matches']>=20:
                    v=np.array(pair['rotation_vector_base_rad']);axes.append(v/np.linalg.norm(v))
            elif pair['joint_change_max_deg']<.001:
                baseline_px.extend(ep);baseline_mm.extend(em)
    singular=np.linalg.svd(np.array(axes),compute_uv=False).tolist() if axes else []
    diverse=len(singular)>1 and singular[1]>.1*singular[0]
    changed=[p for p in pairs if p['included_in_summary'] and p['valid_3d_matches']>=20]
    report=dict(handeye_file=str(args.handeye.resolve()),handeye_sha256=digest,
        scene_count=len(scenes),representative_scenes=[s['name'] for s in representatives],
        pairs_with_motion_and_20_matches=len(changed),
        rotation_axes_singular_values=singular,nonparallel_rotation_evidence=diverse,
        assessment='multi_pose_consistency_available' if diverse and len(changed)>=3 else 'insufficient_pose_diversity',
        verified=False,absolute_handeye_accuracy_established=False,
        symmetric_reprojection_px=stats(px),matched_point_displacement_mm=stats(mm),
        same_pose_baseline=dict(symmetric_reprojection_px=stats(baseline_px),matched_point_displacement_mm=stats(baseline_mm)),
        method=dict(features='SIFT; mutual descriptor matches; ratio < 0.70; lower 20% image masked to exclude gripper',
            depth='Median color-frame Z within 2 px; >=3 samples; depth range 0.15..1.5m; local Z spread <=15mm',
            prediction='T_Cj_Ci = inverse(FK(qj) @ X) @ (FK(qi) @ X), X fixed from calibration JSON',
            statistic='Euclidean pixel residual, both directions; RMS=sqrt(mean(error_px**2)); 3D residual per match',
            residual_filtering='none; descriptor/depth quality only; no ICP, homography, PnP or hand-eye refitting',
            repeated_views='Keep first representative; a new pose requires >2 degrees in at least one joint. Same-pose baseline requires all joints within 0.001 degrees.',
            limitation='Combined hand-eye/FK/joint-zero/depth/feature/scene-static consistency, not isolated absolute hand-eye error',
            stationary_scene='Assumed from user protocol; moving objects and descriptor mismatches can inflate errors'),
        scenes=[dict(name=s['name'],captured_utc=s['snapshot'].meta['captured_utc'],q_rad=s['q'].tolist(),
            snapshot_sha256=hashlib.sha256((s['path']/'snapshot.npz').read_bytes()).hexdigest()) for s in scenes],
        pairs=pairs)
    (out/'report.json').write_text(json.dumps(report,indent=2,allow_nan=False)+'\n')
    np.savez_compressed(out/'residuals.npz',reprojection_px=np.asarray(px),displacement_mm=np.asarray(mm),
                        same_pose_reprojection_px=np.asarray(baseline_px),same_pose_displacement_mm=np.asarray(baseline_mm))
    print(json.dumps({k:v for k,v in report.items() if k not in ['pairs','scenes','method']},indent=2))
    for p in pairs:
        print(p['reference'],p['current'],'motion',p['pose_changed'],'matches',p['valid_3d_matches'],
              'px',p['symmetric_reprojection_px'],'mm',p['matched_point_displacement_mm'])


if __name__=='__main__':
    main()
