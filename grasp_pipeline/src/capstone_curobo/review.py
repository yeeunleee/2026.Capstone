"""Headless, standalone review figures. Never opens a robot or camera."""
from __future__ import annotations
import json
from pathlib import Path
import numpy as np


def save_snapshot_rgb(path: Path, snapshot: Path) -> None:
    """Save the original color image; its pixels are not native depth pixels."""
    import cv2
    with np.load(snapshot, allow_pickle=False) as data:
        if 'rgb' not in data:
            return
        rgb = data['rgb']
    if not cv2.imwrite(str(path), cv2.cvtColor(rgb, cv2.COLOR_RGB2BGR)):
        raise OSError(f'Could not save snapshot RGB image: {path}')


def trajectory_plot_image(trajectory: dict, geometry=None) -> np.ndarray:
    """RGB plot for the viewer, including the limits used by this model."""
    import io
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    import cv2
    fields = ('position', 'velocity', 'acceleration', 'jerk')
    units = ('rad', 'rad/s', 'rad/s²', 'rad/s³')
    time = np.asarray(trajectory['time_s'])
    fig, axes = plt.subplots(4, 1, figsize=(9, 9), sharex=True, layout='constrained')
    for ax, field, unit in zip(axes, fields, units):
        values = trajectory.get(field)
        if values is not None:
            for index, name in enumerate(trajectory['joint_names']):
                ax.plot(time, np.asarray(values)[:, index], color=f'C{index}', label=name)
        ax.set_ylabel(f'{field}\n[{unit}]')
        ax.grid(alpha=.25)
    if geometry:
        lookup = {joint.get('name'): joint for joint in geometry.joints}
        for index, name in enumerate(trajectory['joint_names']):
            limit = lookup[name].find('limit')
            for key in ('lower', 'upper'):
                axes[0].axhline(float(limit.get(key)), color=f'C{index}', alpha=.3, ls='--')
            speed = float(limit.get('velocity'))*geometry.kin['cspace'].get('velocity_scale', 1.)
            for sign in (-1, 1):
                axes[1].axhline(sign*speed, color=f'C{index}', alpha=.3, ls='--')
        for ax, key in ((axes[2], 'max_acceleration'), (axes[3], 'max_jerk')):
            maximum = geometry.kin['cspace'].get(key)
            if maximum is not None:
                for sign in (-1, 1):
                    ax.axhline(sign*float(np.max(maximum)), color='red', ls='--', alpha=.5)
    axes[0].legend(ncol=3, fontsize=8)
    axes[-1].set_xlabel('Planned time [s]')
    stream = io.BytesIO()
    fig.savefig(stream, format='png', dpi=110)
    plt.close(fig)
    return cv2.imdecode(np.frombuffer(stream.getvalue(), dtype=np.uint8), cv2.IMREAD_COLOR)[:, :, ::-1].copy()


def render_candidate_sheet(out: Path, candidate_dir: Path) -> Path:
    """Export all attempted grasps and their recorded IK results as one image."""
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    from .diagnostics import load_json
    from .review_geometry import gripper_segments
    candidate_dir = Path(candidate_dir)
    with np.load(candidate_dir/'grasps.npz', allow_pickle=False) as data:
        poses, scores, points = data['poses'], data['scores'], data['points']
    diag = load_json(candidate_dir/'planning-diagnostics.json') or load_json(candidate_dir/'planning-error.json')
    attempts = {item['index']: item for item in diag.get('candidates', [])}
    count = len(poses)
    fig = plt.figure(figsize=(18, max(4, np.ceil(count/5)*4.)), layout='constrained')
    all_points = np.concatenate([points, *[gripper_segments(pose).reshape(-1, 3) for pose in poses]])
    center = (all_points.min(0)+all_points.max(0))/2
    radius = float(np.ptp(all_points, axis=0).max())*.55
    for index, (pose, score) in enumerate(zip(poses, scores)):
        ax = fig.add_subplot(int(np.ceil(count/5)), 5, index+1, projection='3d')
        attempt = attempts.get(index, {})
        ik = attempt.get('ik', {})
        color = '#ef5350' if ik.get('success') is False else '#22a06b' if ik.get('success') else '#8492a6'
        sample = points[::max(1, len(points)//400)]
        ax.scatter(*sample.T, s=2, color='#dca446', alpha=.7)
        for segment in gripper_segments(pose):
            ax.plot(*segment.T, color=color, lw=2.)
        status = 'IK PASS' if ik.get('success') else 'IK FAIL' if ik else 'NOT TESTED'
        error = ik.get('min_position_error_m')
        feasible = ik.get('constraints_feasible')
        subtitle = f'position: {error*1000:.2f} mm' if error is not None else 'position: not recorded'
        ax.set_title(f'Rank {index+1} (index {index}) | score {score:.3f}\n{status} | {subtitle}\nconstraints: {feasible}', fontsize=9, color=color)
        ax.set(xlim=(center[0]-radius, center[0]+radius), ylim=(center[1]-radius, center[1]+radius),
               zlim=(center[2]-radius, center[2]+radius))
        ax.set_xlabel('X [m]', fontsize=8, labelpad=-4)
        ax.set_ylabel('Y [m]', fontsize=8, labelpad=-4)
        ax.set_box_aspect((1, 1, 1))
        ax.tick_params(labelsize=6)
        ax.view_init(elev=24, azim=-65)
    fig.suptitle('All top-k grasps | object points + schematic hand (+Z approach) | IK position tolerance 5 mm', fontsize=15)
    out = Path(out)
    out.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out, dpi=130)
    plt.close(fig)
    return out


def render_depth(path: Path, frame, *, box=None, seed=None):
    """Native-depth pixels with axes for choosing a CLI ROI; no RGB alignment."""
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    from matplotlib.patches import Rectangle
    fig, ax = plt.subplots(figsize=(9, 7), layout='constrained')
    im = ax.imshow(np.ma.masked_equal(frame.depth_m, 0), vmin=.15, vmax=1.5, cmap='viridis')
    ax.set(xlabel='x [native depth pixel]', ylabel='y [native depth pixel]',
           title='Native depth | object selection')
    ax.grid(alpha=.3)
    if box is not None:
        x0, y0, x1, y1 = box
        ax.add_patch(Rectangle((x0, y0), x1-x0, y1-y0, fill=False, edgecolor='red', linewidth=2))
    if seed is not None:
        ax.plot(*seed, 'r+')
    fig.colorbar(im, ax=ax, label='Depth [m]')
    fig.savefig(path, dpi=120)
    plt.close(fig)


def render_review(out: Path, *, map_path=None, grasps_path=None, plan_path=None):
    if not any((map_path, grasps_path, plan_path)):
        raise ValueError('Supply at least one of --map, --grasps, --plan')
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    out.mkdir(parents=True, exist_ok=True)
    if map_path or grasps_path:
        fig = plt.figure(figsize=(11, 8), layout='constrained')
        ax = fig.add_subplot(projection='3d')
        world = None
        bounds = []
        if map_path:
            with np.load(map_path, allow_pickle=False) as data:
                points, world = data['surface_points'], str(data['world_frame'])
            points = points[::max(1, len(points)//20_000)]
            ax.scatter(*points.T, s=1, c=points[:, 2], cmap='viridis', alpha=.25)
            bounds.append(points)
        if grasps_path:
            with np.load(grasps_path, allow_pickle=False) as data:
                poses, scores, points = data['poses'], data['scores'], data['points']
                meta = json.loads(str(data['meta']))
            if world is not None and world != meta['world_frame']:
                raise ValueError('Map and grasps use different world frames')
            world = meta['world_frame']
            ax.scatter(*points[::max(1, len(points)//2000)].T, s=3, c='#e69524')
            bounds.append(points)
            # Schematic of the public PiPER sweep: x=closing, +z=approach.
            # This is not the calibrated physical collision mesh.
            wire = np.array([[-.035, 0, .13], [-.035, 0, .075], [.035, 0, .075], [.035, 0, .13]])
            for i, (pose, score) in enumerate(zip(poses[:5], scores[:5])):
                vertices = wire @ pose[:3, :3].T + pose[:3, 3]
                ax.plot(*vertices.T, lw=2, label=f'grasp {i}: {score:.3f}')
                bounds.append(vertices)
            ax.legend(loc='upper left')
        if bounds:
            points = np.concatenate(bounds)
            low, high = points.min(0), points.max(0)
            radius = max(float((high-low).max())*.55, .05)
            center = (low+high)/2
            ax.set(xlim=(center[0]-radius, center[0]+radius),
                   ylim=(center[1]-radius, center[1]+radius),
                   zlim=(center[2]-radius, center[2]+radius))
        ax.set(xlabel='x [m]', ylabel='y [m]', zlabel='z [m]', title=f'{world} | offline geometry preview')
        ax.set_box_aspect((1, 1, 1))
        fig.savefig(out/'scene.png', dpi=160)
        plt.close(fig)
    if plan_path:
        record = json.loads(Path(plan_path).read_text())
        phases = record.get('phases', {'motion': record})
        fig, axes = plt.subplots(3, 1, figsize=(11, 9), sharex=True, layout='constrained')
        offset = 0.
        for phase, trajectory in phases.items():
            time = np.asarray(trajectory['time_s'], float)
            if time.ndim != 1 or len(time) < 2 or not np.isfinite(time).all() or np.any(np.diff(time) <= 0):
                raise ValueError('Plan contains invalid trajectory timestamps')
            for ax, field, unit in zip(axes, ('position', 'velocity', 'acceleration'), ('rad', 'rad/s', 'rad/s²')):
                if field not in trajectory:
                    continue
                values = np.asarray(trajectory[field], float)
                if values.shape != (len(time), len(trajectory['joint_names'])) or not np.isfinite(values).all():
                    raise ValueError(f'Invalid {field} in plan')
                for i, name in enumerate(trajectory['joint_names']):
                    ax.plot(time+offset, values[:, i], label=name if offset == 0 else None, color=f'C{i}')
                ax.set_ylabel(f'{field} [{unit}]')
                ax.axvline(offset, color='.7', lw=.6)
                ax.grid(alpha=.2)
            axes[0].annotate(phase, (offset, 1), xycoords=('data', 'axes fraction'), fontsize=9)
            offset += float(time[-1])
        axes[0].legend(ncol=6, loc='lower left', fontsize=8)
        axes[0].set_title('cuRobo timed trajectory | offline preview, no motor execution')
        axes[-1].set_xlabel('Planned motion time [s] (gripper pauses excluded)')
        fig.savefig(out/'trajectory.png', dpi=160)
        plt.close(fig)
