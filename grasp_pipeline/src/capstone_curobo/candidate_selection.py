"""Camera-view priority without discarding candidates by confidence."""
import numpy as np

from .frames import rigid_transform


NUM_CANDIDATES = 200
MAX_PLANNING_CANDIDATES = 40
GOOD_VIEW_DEG = 60.
NO_SCORE_THRESHOLD = -1.
POLICY = 'view60_then_score_v1'


def view_angles_deg(frame, points, poses):
    """Angle between camera→object and the gripper palm→fingertip axis."""
    camera = np.asarray(frame.T_world_depth, dtype=float)
    if 'T_color_depth' in frame.meta:
        camera = camera @ np.linalg.inv(rigid_transform(frame.meta['T_color_depth']))
    direction = np.asarray(points, dtype=float).mean(0)-camera[:3, 3]
    distance = float(np.linalg.norm(direction))
    if not np.isfinite(distance) or distance < 1e-8:
        raise ValueError('Camera and object center must have a finite nonzero separation')
    poses = np.asarray(poses)
    if poses.ndim != 3 or poses.shape[1:] != (4, 4):
        raise ValueError('View angles require Nx4x4 grasp poses')
    return np.degrees(np.arccos(np.clip(poses[:, :3, 2] @ (direction/distance), -1., 1.)))


def priority_order(scores, angles, eligible=None):
    scores, angles = np.asarray(scores), np.asarray(angles)
    if scores.ndim != 1 or scores.shape != angles.shape or not np.isfinite(scores).all() or not np.isfinite(angles).all():
        raise ValueError('Scores and view angles must be matching finite vectors')
    order = np.lexsort((np.arange(len(scores)), -scores, angles >= GOOD_VIEW_DEG))
    if eligible is not None:
        eligible = np.asarray(eligible, dtype=bool)
        if eligible.shape != scores.shape:
            raise ValueError('Eligibility must match the candidate count')
        order = order[eligible[order]]
    return order
