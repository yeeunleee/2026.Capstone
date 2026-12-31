"""Recorded-scene pipeline. Perception and planning never command hardware."""
from __future__ import annotations
import json
from pathlib import Path
import shutil
import time
import numpy as np
from .frames import DepthFrame, select_object, surface_in_mask, rigid_transform


def preview_pipeline(frame: DepthFrame, out: Path, assets: Path, *, box=None, seed=None,
                     support_z=None, robot=None, q=None, graspbase_to_tool=None,
                     fast=False, threshold=.7, max_width_m=.08, cuboids=None):
    # navigation: cuboids = extra fixed obstacles in the PiPER base frame (Scout/basket CAD boxes from
    # robot_stack/arm_default/assembly/collision-model.json): [{name, center, dims}], added to the depth ESDF.
    from .mapping import SceneMapper
    from .grasping import GraspGenerator
    from .review import render_review, render_depth
    from .perception import detect_objects
    report = {'mode': 'offline_preview', 'execution_authorized': False,
              'world_frame': frame.meta['world_frame'], 'timings_s': {}, 'completed_stages': []}
    stage = 'input'
    try:
        frame.save(out/'frame.npz')
        if box is None and seed is not None:
            raise ValueError('--seed requires the optional manual --box')
        if (robot is None) != (graspbase_to_tool is None):
            raise ValueError('Planning requires both --robot and --graspbase-to-tool')
        if robot:
            if frame.meta['world_frame'] not in ('base_link', 'base_link_inspection', 'synthetic_base'):
                raise ValueError('Planning requires a robot-base observation')
            rigid_transform(graspbase_to_tool)
            if q is None:
                q = frame.meta.get('q_capture')
            if q is None:
                raise ValueError('Planning requires --q or capture-time joint feedback')
        stage = 'map'
        started = time.perf_counter()
        options = {'center': (0., 0., .6)} if frame.meta['world_frame'] == 'color_optical' else {}
        mapper = SceneMapper(frame, **options)
        # Only capture-time joints can mask this observation. A planning start
        # override is never substituted for the observed robot configuration.
        mask = None
        if robot and frame.meta.get('q_capture') is not None:
            from .robot_model import RobotGeometry
            mask = RobotGeometry(str(robot)).observation_mask(frame)
        mapper.integrate(frame, excluded=mask)
        mapper.save(out/'map')
        report['timings_s'][stage] = time.perf_counter()-started
        report['completed_stages'].append(stage)
        stage = 'select'
        if box is None:
            objects, planes = detect_objects(frame, excluded=mask, support_z=support_z, max_width_m=max_width_m)
        else:
            raw, selected = select_object(frame, tuple(box), seed=tuple(seed) if seed else None, support_z=support_z)
            objects = [dict(points=raw, mask=selected, box=list(box), seed=seed)]
            planes = []
        selection = dict(mode='automatic' if box is None else 'manual', support_planes=planes,
                         candidates=[{k: v for k, v in obj.items() if k not in ('points', 'mask')} for obj in objects],
                         attempts=[])
        report['selection'] = selection
        (out/'selection.json').write_text(json.dumps(selection, indent=2, allow_nan=False))
        report['completed_stages'].append(stage)
        stage = 'grasp'
        generator = GraspGenerator(assets, fast=fast)
        surface = mapper.surface()
        planner = None
        try:
            for index, obj in enumerate(objects):
                candidate_out = out/'candidates'/f'{index:03}'
                candidate_out.mkdir(parents=True)
                attempt = {'index': index, 'box': obj['box']}
                selection['attempts'].append(attempt)
                try:
                    stage = 'select'
                    points = surface_in_mask(surface, frame, obj['mask'])
                    if len(points) < 100:
                        raise ValueError('Fewer than 100 fused points for the detected object')
                    np.savez_compressed(candidate_out/'object.npz', points=points, mask=obj['mask'], meta=json.dumps(frame.meta))
                    stage = 'grasp'
                    started = time.perf_counter()
                    poses, scores = generator.generate(points, threshold=threshold)
                    report['timings_s'][stage] = report['timings_s'].get(stage, 0.)+time.perf_counter()-started
                    np.savez_compressed(candidate_out/'grasps.npz', poses=poses, scores=scores, points=points,
                        meta=json.dumps(dict(frame.meta, pose_frame='graspgenx_gripper_base', execution_authorized=False)))
                    if robot:
                        stage = 'plan'
                        from .planning import MotionPlanner
                        started = time.perf_counter()
                        if planner is None:
                            extra = None
                            if cuboids:  # navigation
                                from curobo.scene import Cuboid
                                extra = [Cuboid(name=c['name'], dims=list(c['dims']), pose=[*c['center'], 1., 0., 0., 0.]) for c in cuboids]
                            planner = MotionPlanner(str(robot), grid=mapper.esdf(), cuboids=extra)
                        plan = planner.preview_grasps(np.asarray(q), [f'joint{i}' for i in range(1, 7)], poses, graspbase_to_tool, scores)
                        report['timings_s'][stage] = report['timings_s'].get(stage, 0.)+time.perf_counter()-started
                        plan['observation'] = frame.meta
                        (candidate_out/'plan.json').write_text(json.dumps(plan, indent=2, allow_nan=False))
                except ValueError as exc:
                    attempt.update(success=False, failed_stage=stage, error=str(exc))
                    if hasattr(exc, 'diagnostics'):
                        attempt['planning_diagnostics'] = exc.diagnostics
                        (candidate_out/'planning-error.json').write_text(
                            json.dumps(exc.diagnostics, indent=2, allow_nan=False)+'\n')
                    if box is not None:
                        raise
                    continue
                attempt['success'] = True
                selection['selected_index'] = index
                for name in ('object.npz', 'grasps.npz', 'plan.json'):
                    if (candidate_out/name).is_file():
                        shutil.copyfile(candidate_out/name, out/name)
                report['grasp_candidates'] = len(poses)
                report['native_grasp_inference'] = fast
                render_depth(out/'selected_depth.png', frame, box=obj['box'], seed=obj.get('seed'))
                break
            else:
                raise ValueError('No detected object has a feasible grasp: '+
                                 '; '.join(f"object {a['index']}: {a['error']}" for a in selection['attempts']))
        finally:
            (out/'selection.json').write_text(json.dumps(selection, indent=2, allow_nan=False))
            if planner is not None:
                planner.close()
        report['completed_stages'].append('grasp')
        render_review(out/'review', map_path=out/'map'/'map.npz', grasps_path=out/'grasps.npz')
        if robot:
            report['completed_stages'].append('plan')
            render_review(out/'review', plan_path=out/'plan.json')
        report['success'] = True
        return report
    except Exception as exc:
        report.update(success=False, failed_stage=stage, error=f'{type(exc).__name__}: {exc}')
        raise
    finally:
        (out/'pipeline.json').write_text(json.dumps(report, indent=2, allow_nan=False))
