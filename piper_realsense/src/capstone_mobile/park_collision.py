"""Hardware-free parking clearance check in the workspace geometry environment."""
from __future__ import annotations

import hashlib
import json
import math
from pathlib import Path
import sys

import numpy as np


# PATH_CLEARANCE_M = .006
PATH_CLEARANCE_M = -0.1


def file_digest(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def assess(workspace, samples, aperture, tray_yaw_deg=None, *, recover_rest=False):
    assembly = workspace/'robot_stack/arm_default'
    sys.path.insert(0, str(assembly))
    from clearance import ClearanceGate, box_clearance
    from recovery_guard import RecoveryGuard
    from recovery_planner import PairGeometry
    sys.path.insert(0, str(workspace/'grasp_pipeline/src'))
    from capstone_curobo.cad_clearance import (
        CadClearanceRefiner, PARK_PAIR_EXCLUSIONS, checked_collision_columns, configure_gripper_geometry,
    )

    q = np.asarray(samples, dtype=float)
    if q.ndim != 2 or q.shape[1] != 6 or not len(q) or not np.isfinite(q).all():
        raise ValueError('Parking clearance requires finite samples of six joint angles')
    if not 0 <= aperture <= .08:
        raise ValueError('Gripper opening is outside the CAD model range')
    if tray_yaw_deg is not None and not -180 <= tray_yaw_deg <= 180:
        raise ValueError('Tray yaw must be within -180 to +180 degrees')

    root = workspace/'grasp_pipeline'
    if (root/'config/robot_profiles.json').is_file():
        from capstone_curobo.profiles import active_profile
        profile = active_profile(root)
    else:
        profile = dict(park_robot=root/'models/physical_cad_gap3mm_test/piper_physical.yml',
                       park_setup=root/'calibration/physical_setup_cad_gap3mm_test.json')
    model = profile['park_robot']
    record = json.loads(model.with_name('physical_model.json').read_text())
    setup = json.loads(profile['park_setup'].read_text())
    gate = ClearanceGate(model)
    urdf = Path(gate.kin['urdf_path'])
    if (file_digest(model) != record['config_sha256'] or file_digest(urdf) != record['urdf_sha256']
            or record['joint_offsets_rad'] != [0.]*6 or setup['joint_offsets']['offsets_rad'] != [0.]*6):
        raise ValueError('Parking geometry and current arm model disagree; update the CAD model first')
    for source, expected in record['sources'].items():
        if Path(source).suffix.lower() == '.stl' and file_digest(source) != expected:
            raise ValueError(f'Parking collision mesh changed: {source}')

    configure_gripper_geometry(gate, aperture)

    # Limit chassis/floor clearance by height so their XY placement is irrelevant.
    # The tray walls need the installation yaw. Zero is a preview assumption
    # when the operator has not yet supplied that measurement.
    walls = [box for box in gate.boxes if box['name'] in
             ('basket_front', 'basket_back', 'basket_left', 'basket_right')]
    yaw = math.radians(tray_yaw_deg or 0.)
    c, s = math.cos(yaw), math.sin(yaw)
    to_tray = np.array([[c, -s, 0.], [s, c, 0.], [0., 0., 1.]])
    scene = json.loads((assembly/'assembly/scene.json').read_text())
    display_lift = float(scene['display_basket_support']['lift_m'])
    scout_top = next(box['center'][2]+box['dims'][2]/2 for box in gate.boxes
                     if box['name'] == 'scout_cad_envelope')
    chassis_top = max(0., scout_top+max(0., display_lift))
    gate.boxes = [dict(name='scout_floor_height', center=[0., 0., chassis_top-1.],
                       dims=[4., 4., 2.], margin_m=.03)]
    geometry = PairGeometry(gate)
    wall_pairs = [(link, wall) for link in geometry.env_links for wall in walls]
    keys = geometry.keys + [('environment', link, wall['name'], wall['margin_m']) for link, wall in wall_pairs]
    checked_columns = checked_collision_columns(keys, PARK_PAIR_EXCLUSIONS)
    keys = [keys[i] for i in checked_columns]
    refiner = CadClearanceRefiner(gate.kin)
    boxes = {box['name']: box for box in [*gate.boxes, *walls]}
    minimum = float('inf')
    guard = None
    initial_violations = []
    for start in range(0, len(q), 32):
        batch = q[start:start+32]
        gaps, _ = geometry.batch(batch)
        points, frames = geometry.transformed(batch)
        wall_gaps = []
        for link, wall in wall_pairs:
            centers = points[link] @ to_tray
            radii = geometry.radii[link]
            distances = box_clearance(centers.reshape(-1, 3), np.tile(radii, len(batch)),
                                      wall['center'], wall['dims']).reshape(len(batch), -1)
            wall_gaps.append(distances.min(axis=1)-wall['margin_m'])
        gaps = np.column_stack((gaps, *wall_gaps))[:, checked_columns]
        refiner.refine(gaps, keys, frames, boxes, to_tray, PATH_CLEARANCE_M)
        row, col = np.unravel_index(np.argmin(gaps), gaps.shape)
        gap = float(gaps[row, col])
        if not recover_rest and gap < PATH_CLEARANCE_M:
            _, link, other, _ = keys[col]
            raise ValueError(f'Park sample {start+row}: {link} / {other} clearance too small ({gap*1000:.1f} mm)')
        minimum = min(minimum, gap)
        if recover_rest:
            extra = gaps-PATH_CLEARANCE_M
            if guard is None:
                contested = np.flatnonzero(extra[0] < 0)
                initial_violations = [list(keys[i][1:3]) for i in contested]
                if any(keys[i][2] == 'scout_floor_height' for i in contested):
                    raise ValueError('Rest recovery starts too close to the chassis or floor')
                guard = RecoveryGuard(extra[0], keys=keys)
            for index, clearances in enumerate(extra, start):
                try:
                    guard.check(clearances)
                except ValueError as exc:
                    _, link, other, _ = exc.details['pair']
                    raise ValueError(f'Park sample {index}: recovery would worsen or add interference between {link} and {other}') from exc
    if guard is not None:
        if np.any(gaps[-1] < PATH_CLEARANCE_M):
            raise ValueError('Park goal does not clear the initial interference')
        guard.finish()
    return dict(checked_samples=len(q), minimum_extra_clearance_mm=round(minimum*1000, 2),
                goal_extra_clearance_mm=round(float(gaps[-1].min())*1000, 2),
                scope='CAD self-collision, chassis/floor height and tray walls at the input yaw',
                excluded_collision_pairs=[list(pair) for pair in sorted(PARK_PAIR_EXCLUSIONS)],
                cad_refinement=dict(method='conservative CAD separating projection',
                                    checked_pairs=refiner.checked_pairs,
                                    proven_clear_pairs=refiner.proven_clear_pairs),
                initial_violations_recovered=initial_violations,
                aperture_m=aperture, tray_yaw_deg=tray_yaw_deg if tray_yaw_deg is not None else 0.,
                tray_yaw_assumed=tray_yaw_deg is None)


if __name__ == '__main__':
    try:
        request = json.load(sys.stdin)
        result = assess(Path(sys.argv[1]), request['samples'], request['aperture_m'], request.get('tray_yaw_deg'),
                        recover_rest=request.get('recover_rest') is True)
        print(json.dumps(result, allow_nan=False))
    except (ValueError, KeyError, OSError, ImportError) as exc:
        print(exc, file=sys.stderr)
        raise SystemExit(1)
