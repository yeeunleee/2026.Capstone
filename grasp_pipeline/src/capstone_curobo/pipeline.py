"""Recorded-scene pipeline. Perception and planning never command hardware."""
from __future__ import annotations
import json
from pathlib import Path
import shutil
import time
import numpy as np
from .frames import DepthFrame, select_object, rigid_transform
from .object_cloud import observed_object_cloud
from .candidate_selection import (NO_SCORE_THRESHOLD, MAX_PLANNING_CANDIDATES,
                                  POLICY as SELECTION_POLICY, view_angles_deg, priority_order)
from .diagnostics import atomic_json, progress
from .sam3_runtime import DEFAULT_OBJECT_CONFIDENCE
from .run_resources import defer_review


class ObjectPlanningError(ValueError):
    """Detected objects remain, but none has a feasible grasp plan."""


def preview_pipeline(frame: DepthFrame, out: Path, assets: Path, *, box=None, seed=None,
                     support_z=None, robot=None, q=None, graspbase_to_tool=None,
                     fast=False, threshold=NO_SCORE_THRESHOLD, max_width_m=.08, interactive=False,
                     closing_noise_tolerant=False, stop_after='lift', reuse_planner=True,
                     prompt=None, object_confidence=DEFAULT_OBJECT_CONFIDENCE, exclusion_regions=(), skip_centers=(),
                     allow_empty=False, use_runtime=False, prepared_objects=None,
                     export_objects=False, render_artifacts=True, target_mask=None):
    from .mapping import SceneMapper
    from .grasping import GraspGenerator
    from .review import render_review, render_depth
    from .perception import ObjectDetectionError, detect_objects, support_planes
    from .segmentation import target_exclusion_mask
    report = {'mode': 'offline_preview', 'execution_authorized': False,
              'world_frame': frame.meta['world_frame'], 'timings_s': {}, 'completed_stages': []}
    pipeline_started = time.perf_counter()
    if use_runtime:
        if not reuse_planner:
            raise ValueError('Resident mapping requires the reusable planner')
        from .runtime_client import RemoteMapper, GraspServiceClient
        SceneMapper = lambda current, **options: RemoteMapper(current, frame_path=out/'frame.npz', **options)
        GraspGenerator = GraspServiceClient
        report['runtime'] = dict(resident=True)
    stage = 'input'
    try:
        progress(out, stage)
        frame.save(out/'frame.npz')
        if frame.meta.get('firmware_limits') is not None:
            from .firmware_timing import normalize_limits
            normalize_limits(frame.meta['firmware_limits'])
        if box is None and seed is not None:
            raise ValueError('--seed requires the optional manual --box')
        if interactive and box is not None:
            raise ValueError('--select and --box cannot be combined')
        if prompt is not None and (interactive or box is not None or seed is not None):
            raise ValueError('--prompt cannot be combined with click selection, --box or --seed')
        if stop_after not in ('approach', 'grasp', 'lift'):
            raise ValueError('stop_after must be approach, grasp or lift')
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
        progress(out, stage)
        # A run must remain reviewable after the working model is rebuilt.
        if robot and Path(robot).is_file():
            import hashlib
            import yaml
            model = yaml.safe_load(Path(robot).read_text())
            model_out = out/'model'
            model_out.mkdir(exist_ok=True)
            source_urdf = Path(model['robot_cfg']['kinematics']['urdf_path'])
            shutil.copyfile(source_urdf, model_out/'robot.urdf')
            model['robot_cfg']['kinematics']['urdf_path'] = str((model_out/'robot.urdf').resolve())
            (model_out/'robot.yml').write_text(yaml.safe_dump(model, sort_keys=False))
            physical = Path(robot).with_name('physical_model.json')
            if physical.is_file():
                shutil.copyfile(physical, model_out/'physical_model.json')
            atomic_json(out/'review-context.json', dict(robot=str(Path(robot).resolve()),
                model_sha256=hashlib.sha256(Path(robot).read_bytes()).hexdigest(),
                T_graspbase_tool=np.asarray(graspbase_to_tool).tolist(),
                q_start_rad=np.asarray(q).tolist(), joint_names=[f'joint{i}' for i in range(1, 7)]))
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
        if use_runtime:
            report['runtime']['mapping'] = mapper.stats
        report['timings_s'][stage] = time.perf_counter()-started
        report['completed_stages'].append(stage)
        stage = 'select'
        progress(out, stage)
        # Fixed RGB self pixels restrict targets only. Keep the collision map's
        # existing observation/robot exclusion contract unchanged.
        selection_excluded = mask
        from .rgb_exclusion import RgbExclusion
        if RgbExclusion.applies_to(frame.meta.get('camera_serial')):
            from .segmentation import RgbDepthProjection
            projection = RgbDepthProjection(frame)
            selection_excluded = projection.excluded_depth.copy()
            if mask is not None:
                selection_excluded |= mask
            projection.exclusion.publish(out, projection.rgb, depth_mask=projection.excluded_depth)
        detection = None
        if target_mask is not None:
            if prompt is not None or interactive or box is not None or seed is not None or prepared_objects is not None:
                raise ValueError('Reviewed target selection is exclusive')
            from .frozen_target import load_target
            objects, planes = [load_target(target_mask, frame, selection_excluded)], []
        elif prepared_objects is not None:
            objects, planes = prepared_objects, []
            if not objects:
                raise ValueError('Prepared selection has no objects')
        elif prompt is not None:
            from .prompt_objects import detect_prompt_objects
            try:
                objects, planes, detection = detect_prompt_objects(frame, out, prompt=prompt,
                    confidence=object_confidence, excluded=selection_excluded, support_z=support_z,
                    max_width_m=max_width_m, exclusion_regions=exclusion_regions,
                    **(dict(use_runtime=True) if use_runtime else {}))
            except ObjectDetectionError as exc:
                selection = dict(mode='text', prompt=prompt, candidates=[], attempts=[],
                                 diagnostics=exc.diagnostics, error=str(exc))
                report['selection'] = selection
                atomic_json(out/'selection.json', selection)
                raise
        elif interactive:
            # SAM3 selects directly from RGB; depth clusters do not constrain
            # which pixels the user can select.
            objects = []
            try:
                observed, _ = frame.points(None if selection_excluded is None else ~selection_excluded)
                planes = support_planes(observed, support_z=support_z)
            except ValueError:
                planes = []
        elif box is None:
            try:
                objects, planes = detect_objects(frame, excluded=selection_excluded, support_z=support_z, max_width_m=max_width_m)
            except ObjectDetectionError as exc:
                selection = dict(mode='automatic', support_planes=exc.diagnostics.get('support_planes', []),
                                 candidates=[], attempts=[], diagnostics=exc.diagnostics, error=str(exc))
                report['selection'] = selection
                atomic_json(out/'selection.json', selection)
                raise
        else:
            raw, selected = select_object(frame, tuple(box), seed=tuple(seed) if seed else None, support_z=support_z)
            if selection_excluded is not None:
                selected &= ~selection_excluded
                raw, _ = frame.points(selected)
            objects = [dict(points=raw, mask=selected, box=list(box), seed=seed)]
            planes = []
        selection = dict(mode='reviewed' if target_mask is not None else 'text' if prompt is not None else 'interactive' if interactive else 'automatic' if box is None else 'manual', support_planes=planes,
                         candidates=[{k: v for k, v in obj.items() if k not in ('points', 'mask', 'object_cloud')} for obj in objects],
                         attempts=[])
        if detection is not None:
            selection.update(prompt=prompt, segmentation='sam3_text', diagnostics=detection)
        report['selection'] = selection
        if export_objects:
            from .lookahead import save_scene
            report['prepared_scene'] = str(save_scene(frame, objects, out).resolve())
        (out/'selection.json').write_text(json.dumps(selection, indent=2, allow_nan=False))
        report['completed_stages'].append(stage)
        # The displayed background and the planner map may use TSDF. Object
        # selection and grasp input always come directly from captured depth.
        surface, _ = frame.points(None if mask is None else ~mask)
        objects_to_try = list(enumerate(objects))
        if skip_centers:
            centers = np.asarray(skip_centers, dtype=float)
            if centers.ndim != 2 or centers.shape[1] != 3 or not np.isfinite(centers).all():
                raise ValueError('Skipped object centers must be finite base-frame XYZ')
            selection['skipped_indices'] = [index for index, obj in objects_to_try
                if np.min(np.linalg.norm(centers-np.asarray(obj['centroid_m']), axis=1)) <= .03]
            objects_to_try = [(index, obj) for index, obj in objects_to_try
                              if index not in selection['skipped_indices']]
        if not objects_to_try and prompt is not None:
            selection['status'] = 'empty' if not objects else 'unpickable'
            atomic_json(out/'selection.json', selection)
            if not allow_empty:
                raise ValueError('No eligible objects detected for the text prompt')
            report.update(success=True, status=selection['status'])
            return report
        if interactive:
            from .object_picker import select_object_interactively
            stage = 'object_selection'
            progress(out, stage)
            chosen = select_object_interactively(frame, objects, surface, out, excluded=selection_excluded,
                **(dict(use_runtime=True) if use_runtime else {}))
            if type(chosen) is not int or not 0 <= chosen < len(objects):
                raise ValueError('Invalid selected object index')
            selection['requested_index'] = chosen
            selection['segmentation'] = 'sam3'
            selection['candidates'] = [{k: v for k, v in obj.items() if k not in ('points', 'mask', 'object_cloud')} for obj in objects]
            atomic_json(out/'selection.json', selection)
            objects_to_try = [(chosen, objects[chosen])]
        stage = 'grasp'
        initialized_at = time.perf_counter()
        generator = GraspGenerator(assets, fast=fast)
        report['timings_s']['grasp_initialization'] = time.perf_counter()-initialized_at
        planner = None
        planning_mapper = None
        try:
            for index, obj in objects_to_try:
                candidate_out = out/'candidates'/f'{index:03}'
                candidate_out.mkdir(parents=True)
                attempt = {'index': index, 'box': obj['box']}
                if 'centroid_m' in obj:
                    attempt['centroid_m'] = obj['centroid_m']
                selection['attempts'].append(attempt)
                try:
                    stage = 'select'
                    progress(out, stage, object_index=index)
                    cloud = obj.get('object_cloud')
                    if cloud is None:
                        cloud = observed_object_cloud(frame, obj['mask'])
                    points = cloud.points
                    np.savez_compressed(candidate_out/'object.npz', points=points, mask=obj['mask'],
                        cleaned_mask=cloud.mask, point_cloud=json.dumps(cloud.report), meta=json.dumps(frame.meta))
                    atomic_json(candidate_out/'object-cloud.json', cloud.report)
                    attempt['object_cloud'] = cloud.report
                    stage = 'grasp'
                    progress(out, stage, object_index=index)
                    started = time.perf_counter()
                    poses, scores = generator.generate(points, threshold=threshold,
                                                       trace_path=candidate_out/'raw-grasps.npz')
                    if use_runtime:
                        report['runtime']['grasp'] = generator.stats
                    report['timings_s'][stage] = report['timings_s'].get(stage, 0.)+time.perf_counter()-started
                    selection_started = time.perf_counter()
                    angles = view_angles_deg(frame, points, poses)
                    report['timings_s']['view_angles'] = report['timings_s'].get('view_angles', 0.)+time.perf_counter()-selection_started
                    source_ids = getattr(generator, 'selected_source_ids', None)
                    if not isinstance(source_ids, np.ndarray) or source_ids.shape != scores.shape:
                        source_ids = np.arange(len(poses))
                    np.savez_compressed(candidate_out/'grasps.npz', poses=poses, scores=scores, points=points,
                        view_angle_deg=angles, source_ids=source_ids,
                        meta=json.dumps(dict(frame.meta, pose_frame='graspgenx_gripper_base', execution_authorized=False)))
                    if robot:
                        stage = 'gripper_collision'
                        progress(out, stage, object_index=index)
                        from .gripper_collision import GripperCollisionChecker
                        gripper_checker = GripperCollisionChecker(robot, frame, points, graspbase_to_tool)
                        # Approach-only requests never pre-test a future grasp.
                        # [2026-12-08 speed change] was: [gripper_checker.check_pose(p) for p in poses]
                        # check_poses returns the identical list (verified on saved runs) using one batched,
                        # multi-core KD-tree query. Backup: robot_stack/backups/grasp-speed-20261208/orig/pipeline.py
                        checks = gripper_checker.check_poses(poses) if stop_after != 'approach' else [None]*len(poses)
                        metadata = [dict(source_id=int(source_ids[i]), score=float(scores[i]),
                            view_angle_deg=float(angles[i]), eligible=checks[i] is None or checks[i]['ok'] is True,
                            gripper_pose_check=checks[i]) for i in range(len(poses))]
                        eligible = np.array([m['eligible'] for m in metadata])
                        full_order = priority_order(scores, angles, eligible)
                        order = full_order[:MAX_PLANNING_CANDIDATES]
                        candidate_selection = dict(policy=SELECTION_POLICY, generated=len(poses),
                            score_threshold=threshold, good_view_deg=60., max_planning_candidates=MAX_PLANNING_CANDIDATES,
                            priority_order=full_order.tolist(), planning_order=order.tolist(), candidates=metadata)
                        atomic_json(candidate_out/'candidate-selection.json', candidate_selection)
                        report['timings_s']['candidate_selection'] = report['timings_s'].get('candidate_selection', 0.)+time.perf_counter()-selection_started
                        stage = 'planning_map'
                        progress(out, stage, object_index=index)
                        mapped_at = time.perf_counter()
                        excluded, exclusion = target_exclusion_mask(frame, obj['mask'], target_points=points)
                        robot_mask = np.zeros_like(excluded) if mask is None else mask
                        combined = excluded | robot_mask
                        if planning_mapper is None:
                            planning_mapper = SceneMapper(frame, **options)
                        else:
                            planning_mapper.reset()
                        planning_mapper.integrate(frame, excluded=combined)
                        planning_map = candidate_out/'planning-map'
                        planning_mapper.save(planning_map, save_tsdf=False,
                                             robot_masked_pixels=int(robot_mask.sum()))
                        if use_runtime:
                            report['runtime']['planning_map'] = planning_mapper.stats
                        excluded_points, _ = frame.points(excluded & ~robot_mask)
                        np.savez_compressed(candidate_out/'target-exclusion.npz',
                            mask=excluded, target_mask=obj['mask'], robot_mask=robot_mask,
                            target_points=points, excluded_points=excluded_points)
                        atomic_json(candidate_out/'target-exclusion.json', exclusion)
                        report['timings_s']['planning_map'] = report['timings_s'].get('planning_map', 0.)+time.perf_counter()-mapped_at
                        stage = 'plan'
                        progress(out, stage, object_index=index)
                        from .planning import MotionPlanner
                        started = time.perf_counter()
                        if not reuse_planner:
                            if planner is None:
                                planner = MotionPlanner(str(robot), grid=planning_mapper.esdf())
                            else:
                                planner.update_grid(planning_mapper.esdf())

                        def check_gripper(candidate_plan):
                            progress(out, 'gripper_collision', object_index=index)
                            candidate_plan['observation'] = frame.meta
                            checked_at = time.perf_counter()
                            checked = gripper_checker.check_plan(candidate_plan)
                            report['timings_s']['gripper_collision'] = report['timings_s'].get('gripper_collision', 0.)+time.perf_counter()-checked_at
                            return checked

                        if reuse_planner:
                            from .planner_service import plan_scene
                            plan, service = plan_scene(robot, out/'frame.npz', candidate_out, q, graspbase_to_tool, stop_after)
                            report['planning_service'] = service
                            report['timings_s']['planner_initialization'] = service['initialization_s']
                            report['timings_s']['planner_search'] = service['planning_s']
                            report['timings_s']['gripper_collision'] = service.get('gripper_check_s', 0.)
                        else:
                            plan = planner.preview_grasps(np.asarray(q), [f'joint{i}' for i in range(1, 7)], poses, graspbase_to_tool, scores,
                                                          diagnostics_path=candidate_out/'planning-diagnostics.json',
                                                          candidate_order=order, candidate_metadata=metadata,
                                                          gripper_check=check_gripper, stop_after=stop_after,
                                                          **(dict(firmware_limits=frame.meta['firmware_limits'])
                                                             if frame.meta.get('firmware_limits') is not None else {}))
                        report['timings_s'][stage] = report['timings_s'].get(stage, 0.)+time.perf_counter()-started
                        plan['observation'] = frame.meta
                        plan['planning_map'] = str((planning_map/'map.npz').resolve())
                        plan['target_exclusion'] = exclusion
                        plan['object_cloud'] = cloud.report
                        plan['candidate_selection'] = {k: v for k, v in candidate_selection.items() if k != 'candidates'}
                        stage = 'gripper_collision'
                        checked = plan.get('gripper_collision_check')
                        if checked is None:
                            checked = check_gripper(plan)
                        plan['gripper_collision_policy'] = checked['policy']
                        plan['gripper_collision_checked'] = checked['ok'] is True
                        plan['gripper_collision_check'] = checked
                        plan['closing_sweep_collision_checked'] = False
                        attempt['gripper_collision_checked'] = checked['ok'] is True
                        atomic_json(candidate_out/'gripper-collision.json', checked)
                        (candidate_out/'plan.json').write_text(json.dumps(plan, indent=2, allow_nan=False))
                except ValueError as exc:
                    attempt.update(success=False, failed_stage=stage, error=str(exc))
                    progress(out, stage, object_index=index, error=str(exc))
                    if hasattr(exc, 'diagnostics'):
                        attempt['planning_diagnostics'] = exc.diagnostics
                        (candidate_out/'planning-error.json').write_text(
                            json.dumps(exc.diagnostics, indent=2, allow_nan=False)+'\n')
                    if box is not None or interactive:
                        raise
                    atomic_json(out/'selection.json', selection)
                    continue
                attempt['success'] = True
                selection['selected_index'] = index
                for name in ('object.npz', 'object-cloud.json', 'grasps.npz', 'plan.json', 'gripper-collision.json', 'candidate-selection.json',
                             'target-exclusion.npz', 'target-exclusion.json'):
                    if (candidate_out/name).is_file():
                        shutil.copyfile(candidate_out/name, out/name)
                report['grasp_candidates'] = len(poses)
                report['native_grasp_inference'] = fast
                if render_artifacts and not defer_review('depth', frame=str((out/'frame.npz').resolve()),
                        output=str((out/'selected_depth.png').resolve()), box=obj['box'], seed=obj.get('seed')):
                    render_depth(out/'selected_depth.png', frame, box=obj['box'], seed=obj.get('seed'))
                break
            else:
                raise ObjectPlanningError('No detected object has a feasible grasp: '+
                                 '; '.join(f"object {a['index']}: {a['error']}" for a in selection['attempts']))
        finally:
            (out/'selection.json').write_text(json.dumps(selection, indent=2, allow_nan=False))
            if planner is not None:
                planner.close()
        report['completed_stages'].append('grasp')
        if render_artifacts and not defer_review('review', output=str((out/'review').resolve()),
                map_path=str((out/'map/map.npz').resolve()), grasps_path=str((out/'grasps.npz').resolve())):
            render_review(out/'review', map_path=out/'map'/'map.npz', grasps_path=out/'grasps.npz')
        if robot:
            report['completed_stages'].append('plan')
            if render_artifacts and not defer_review('review', output=str((out/'review').resolve()), plan_path=str((out/'plan.json').resolve())):
                render_review(out/'review', plan_path=out/'plan.json')
        report['success'] = True
        return report
    except Exception as exc:
        report.update(success=False, failed_stage=stage, error=f'{type(exc).__name__}: {exc}')
        raise
    finally:
        report['timings_s']['pipeline_total'] = time.perf_counter()-pipeline_started
        atomic_json(out/'pipeline.json', report)
        progress(out, 'complete' if report.get('success') else 'failed',
                 error=report.get('error'), failed_stage=report.get('failed_stage'))
