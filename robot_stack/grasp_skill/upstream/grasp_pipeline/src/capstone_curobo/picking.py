"""RGB-D capture, grasp preview and explicit, validated execution."""
from __future__ import annotations
import json
from pathlib import Path
import time
import tomllib
import numpy as np
from .calibration import import_in_base
from .capture import capture_snapshot
from .execution import dispatch, PHASES
from .frames import rigid_transform
from .physical import digest, joint_offsets, model_context
from .pipeline import preview_pipeline
from .review import render_depth


def pick_rgbd(root: Path, out: Path, *, box=None, setup_path: Path, handeye_path: Path,
              robot: Path, mobile_config: Path, snapshot: Path | None = None,
              seed=None, support_z=None, fast=False, threshold=.7,
              move=False, stop_after='grasp', max_age=30., cuboids=None, override_checks=False) -> dict:
    # navigation: cuboids -> preview_pipeline; override_checks skips only the unverified-calibration/collision
    # readiness reasons (see execution.OVERRIDABLE); freshness, stationary and offset checks always apply.
    """Never enable hardware unless --move and all existing checks pass.

    The caller creates a fresh output directory and prepares the GPU runtime.
    A single device profile is used for both capture and execution.
    """
    started = time.monotonic()
    report = {'status': 'running', 'motion_requested': move, 'stop_after': stop_after,
              'completed_stages': [], 'output_dir': str(out.resolve())}
    stage = 'preflight'
    try:
        if box is not None:
            x0, y0, x1, y1 = box
            if not (0 <= x0 < x1 and 0 <= y0 < y1):
                raise ValueError('--box requires 0 <= x0 < x1 and 0 <= y0 < y1')
            if seed is not None and not (x0 <= seed[0] < x1 and y0 <= seed[1] < y1):
                raise ValueError('--seed must be inside --box')
        elif seed is not None:
            raise ValueError('--seed is only used with the optional manual --box')
        if stop_after not in PHASES:
            raise ValueError('Unknown stop-after phase')
        if not np.isfinite(max_age) or not 0 < max_age <= 3600:
            raise ValueError('--max-age must be within (0, 3600] seconds')
        if not np.isfinite(threshold) or not 0 <= threshold <= 1:
            raise ValueError('--threshold must be within [0, 1]')
        if support_z is not None and not np.isfinite(support_z):
            raise ValueError('--support-z must be finite')
        report.update(selection_mode='automatic' if box is None else 'manual',
                      box=None if box is None else list(box), seed=None if seed is None else list(seed),
                      support_z=support_z, threshold=threshold, native_fast=fast, max_age_s=max_age)
        setup_path, handeye_path, robot, mobile_config = (
            Path(p).resolve() for p in (setup_path, handeye_path, robot, mobile_config))
        setup = json.loads(setup_path.read_text())
        handeye = json.loads(handeye_path.read_text())
        config = tomllib.loads(mobile_config.read_text())
        if config['camera']['serial'] != handeye['camera_serial']:
            raise ValueError('Device profile camera serial does not match hand-eye')
        context = model_context(robot)
        if context is None:
            raise ValueError('Requires a physical model; run build-physical first')
        sources = context['sources']
        for path in (setup_path, handeye_path):
            if sources.get(str(path)) != digest(path):
                raise ValueError(f'Physical model does not use {path}; rebuild with the selected setup and hand-eye')
        if not np.allclose(joint_offsets(setup), context.get('joint_offsets_rad', [0.]*6), atol=1e-9):
            raise ValueError('Physical model joint offsets differ from selected setup')
        transform = rigid_transform(context['T_graspbase_tool'])
        report.update(robot=str(robot), setup=str(setup_path), handeye=str(handeye_path),
                      mobile_config=str(mobile_config))
        report['completed_stages'].append(stage)

        stage = 'capture' if snapshot is None else 'snapshot'
        if snapshot is None:
            capture_out = out/'capture'
            capture_out.mkdir()
            snapshot = capture_snapshot(root, capture_out, with_robot=True, mobile_config=mobile_config)
        else:
            snapshot = Path(snapshot).resolve()
        report['snapshot'] = str(snapshot)
        report['completed_stages'].append(stage)

        stage = 'import'
        frame = import_in_base(snapshot, handeye_path, root.parent/'rgbd_capture/models/piper_mdh.json', setup)
        frame.save(out/'base-frame.npz')
        h, w = frame.depth_m.shape
        if box is not None and (x1 > w or y1 > h):
            raise ValueError(f'--box must fit the native depth image ({w}x{h})')
        render_depth(out/'depth.png', frame, box=box, seed=seed)
        report['completed_stages'].append(stage)

        stage = 'pipeline'
        pipeline_out = out/'pipeline'
        pipeline_out.mkdir()
        preview_pipeline(frame, pipeline_out, root/'assets', box=box, seed=seed,
                         support_z=support_z, robot=robot, graspbase_to_tool=transform,
                         fast=fast, threshold=threshold, max_width_m=context.get('aperture_m', .08), cuboids=cuboids)
        report['plan'] = str((pipeline_out/'plan.json').resolve())
        report['completed_stages'].append(stage)

        stage = 'execution-check'
        check = dispatch(root, pipeline_out/'plan.json', robot, stop_after=stop_after,
                         max_age=max_age, mobile_config=mobile_config, override=override_checks)
        (out/'execution-check.json').write_text(json.dumps(check, indent=2, allow_nan=False)+'\n')
        report['execution_check'] = check
        report['completed_stages'].append(stage)
        if not move:
            report['status'] = 'preview'
            return report
        if not check['ready_with_override']:  # navigation: equals 'ready' unless override_checks
            report['status'] = 'blocked'
            raise ValueError('Motion blocked: '+'; '.join(r for r in check['reasons'] if r not in check['overridden_reasons']))

        stage = 'execute'
        report['execution_log'] = str((out/'execution.json').resolve())
        # Dispatch and the worker recheck model, freshness and feedback. Do not
        # upgrade calibration or closing/held-object collision flags here.
        report['execution'] = dispatch(root, pipeline_out/'plan.json', robot, move=True,
                                       stop_after=stop_after, max_age=max_age,
                                       mobile_config=mobile_config, out=out/'execution.json', override=override_checks)
        report['completed_stages'].append(stage)
        report['status'] = 'completed'
        return report
    except BaseException as exc:
        if report['status'] != 'blocked':
            report['status'] = 'interrupted' if isinstance(exc, KeyboardInterrupt) else 'failed'
        report.update(failed_stage=stage, error=f'{type(exc).__name__}: {exc}')
        raise
    finally:
        report['elapsed_s'] = time.monotonic()-started
        (out/'pick.json').write_text(json.dumps(report, indent=2, allow_nan=False)+'\n')
