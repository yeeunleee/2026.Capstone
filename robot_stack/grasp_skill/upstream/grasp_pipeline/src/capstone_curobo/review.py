"""Headless, standalone review figures. Never opens a robot or camera."""
from __future__ import annotations
import json
from pathlib import Path
import numpy as np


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
