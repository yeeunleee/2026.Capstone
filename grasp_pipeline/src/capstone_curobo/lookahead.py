"""One-target lookahead from initial SAM3 objects; workers never access camera/CAN."""
from __future__ import annotations

import argparse
import copy
import json
import os
from pathlib import Path
import shutil
import subprocess
import sys
import time

import numpy as np
from scipy.spatial import cKDTree

from .diagnostics import atomic_json, load_json
from .frames import DepthFrame
from .object_cloud import ObjectCloud, observed_object_cloud, points_sha256
from .sam3_runtime import DEFAULT_OBJECT_CONFIDENCE


PREPARED_TARGET_COVERAGE = .95
# [2026-12-08 speed change] Lookahead reuse only (reuse_candidate). Backup: robot_stack/backups/grasp-speed-20261208/orig/
# Before: reuse required 95% of the original target surface to be re-observed within 4 mm. Of 33 recent reuse attempts,
# 12 were dropped by that rule, 8 of them at 83-94% coverage with <= 2.5 mm displacement (depth noise, not motion), and
# each drop cost a full replan (~10 s). Now 80% is enough to TRY reuse; everything else is unchanged and still decides:
# - displacement of corresponding surface points must stay <= 3 mm (same rule as before),
# - the planner service 'validate' step re-checks the cached trajectory against the fresh scene (all robot links)
#   and re-runs the open-gripper check on the planned path with BOTH the original and the CURRENT target cloud.
# Any failure still falls back to a full replan. frozen_target.py already accepts 60% for its allow_partial path.
PARTIAL_REUSE_COVERAGE = .80


def save_scene(frame, objects, out):
    """Persist the exact clouds used by SAM3 selection, before any robot motion."""
    arrays, records = {}, []
    for index, obj in enumerate(objects):
        cloud = obj.get('object_cloud')
        if cloud is None:
            continue
        arrays[f'mask_{index}'] = obj['mask']
        arrays[f'points_{index}'] = cloud.points
        arrays[f'clean_{index}'] = cloud.mask
        record = {key: value for key, value in obj.items() if key not in ('mask', 'points', 'object_cloud')}
        records.append(dict(record, scene_index=index, cloud_report=cloud.report))
    out = Path(out)
    archive = out/'scene-objects.npz'
    np.savez_compressed(archive, **arrays)
    path = out/'scene.json'
    atomic_json(path, dict(frame=str((out/'frame.npz').resolve()), objects_file=str(archive.resolve()),
                           objects=records, observation_time=frame.meta.get('host_monotonic_s')))
    return path


def load_objects(scene_path, indices=None):
    scene = load_json(Path(scene_path))
    if not scene or not scene.get('frame') or not scene.get('objects_file'):
        raise ValueError('Initial SAM3 scene is incomplete')
    objects = []
    with np.load(scene['objects_file'], allow_pickle=False) as data:
        for record in scene['objects']:
            index = record['scene_index']
            if indices is not None and index not in indices:
                continue
            points = data[f'points_{index}'].copy()
            report = record['cloud_report']
            if points_sha256(points) != report['points_sha256']:
                raise ValueError('Prepared object cloud changed since SAM3 selection')
            cloud = ObjectCloud(points, data[f'clean_{index}'].copy(), report)
            obj = {key: value for key, value in record.items() if key != 'cloud_report'}
            obj.update(mask=data[f'mask_{index}'].copy(), points=points, object_cloud=cloud)
            objects.append(obj)
    return scene, objects


def verify_target(scene_path, index, fresh, *, required_coverage=PREPARED_TARGET_COVERAGE):
    """Require the original target surface to remain visible at its world pose."""
    scene, objects = load_objects(scene_path, [index])
    if len(objects) != 1:
        raise ValueError('Prepared target no longer exists in the source scene')
    obj = objects[0]
    original = DepthFrame.load(scene['frame'])
    for key in ('camera_serial', 'handeye_sha256', 'world_frame', 'joint_offsets_rad'):
        if original.meta.get(key) != fresh.meta.get(key):
            raise ValueError(f'Prepared target calibration/device changed: {key}')
    reference, _ = original.points(obj['mask'])
    current, uv = fresh.points()
    if len(reference) < 80 or len(current) < 80:
        raise ValueError('Too few observed target/scene points for lookahead validation')
    match_distance = .006
    nearby = np.all((current >= reference.min(axis=0) - match_distance)
                    & (current <= reference.max(axis=0) + match_distance), axis=1)
    current, uv = current[nearby], uv[nearby]
    distances, _ = cKDTree(reference).query(current, k=1)
    matched = distances <= match_distance
    observed = current[matched]
    if len(observed) < 80:
        raise ValueError('Prepared target disappeared or moved')
    reverse, correspondence = cKDTree(observed).query(reference, k=1)
    coverage = float(np.mean(reverse <= .004))
    # A raw centroid moves when sampling density/viewpoint changes. Estimate
    # displacement from corresponding visible surface points instead.
    paired = reverse <= .004
    displacement = np.median(observed[correspondence[paired]]-reference[paired], axis=0) if paired.any() else np.full(3, np.inf)
    center_error = float(np.linalg.norm(displacement))
    if coverage < required_coverage or center_error > .003:
        raise ValueError(f'Prepared target changed: coverage={coverage:.3f}, center_error={center_error:.4f}m')
    mask = np.zeros(fresh.depth_m.shape, bool)
    pixels = uv[matched]
    mask[pixels[:, 1], pixels[:, 0]] = True
    return obj, mask, dict(coverage=coverage, correspondence_displacement_m=center_error,
                            displacement_xyz_m=displacement.tolist(),
                            match_distance_m=match_distance, surface_tolerance_m=.004, required_coverage=required_coverage)


def reuse_candidate(candidate, fresh, out, robot, transform, *, object_confidence=DEFAULT_OBJECT_CONFIDENCE):
    """Revalidate target and complete path against a new observation, then publish."""
    from .motion_settings import load_motion_settings
    from .physical import model_context
    from .planner_service import ensure_service, rpc
    from .robot_model import RobotGeometry
    from .segmentation import target_exclusion_mask
    out = Path(out)
    prepared = Path(candidate['pipeline'])
    plan = load_json(prepared/'plan.json')
    context = model_context(Path(robot))
    if not plan or plan.get('physical_model') != context or plan.get('model_sha256') != context['config_sha256']:
        raise ValueError('Prepared plan uses a different physical model')
    if plan.get('motion_settings') != load_motion_settings().record():
        raise ValueError('Motion policy changed since lookahead planning')
    plan = copy.deepcopy(plan)
    if fresh.meta.get('firmware_limits') is not None:
        from .firmware_timing import retime_to_firmware
        plan['firmware_timing'] = retime_to_firmware(plan['phases'], fresh.meta['firmware_limits'],
                                                    load_motion_settings().max_velocity_rad_s)
        for name, timing in plan['firmware_timing']['phases'].items():
            if name in plan.get('phase_time_scales', {}):
                plan['phase_time_scales'][name] *= timing['time_scale']
            if name in plan.get('phase_speedup', {}):
                plan['phase_speedup'][name] /= timing['time_scale']
    start = np.asarray(plan['phases']['approach']['position'][0], float)
    actual = np.asarray(fresh.meta.get('q_capture'), float)
    if actual.shape != (6,) or not np.isfinite(actual).all() or np.max(np.abs(start-actual)) > .075:
        raise ValueError('Park return differs from lookahead start')
    # [2026-12-08 speed change] was: verify_target(candidate['scene'], candidate['scene_index'], fresh)  (95% coverage)
    obj, target_mask, target_check = verify_target(candidate['scene'], candidate['scene_index'], fresh,
                                                   required_coverage=PARTIAL_REUSE_COVERAGE)
    # Recorded in plan['lookahead']['target_validation'] so partial-coverage reuses can be reviewed later.
    target_check['partial_reuse'] = target_check['coverage'] < PREPARED_TARGET_COVERAGE
    if obj.get('sam3', {}).get('score', 0.) < object_confidence:
        raise ValueError('Prepared target does not meet the current detection threshold')
    if (plan.get('object_cloud') or {}).get('points_sha256') != obj['object_cloud'].report['points_sha256']:
        raise ValueError('Prepared grasp and selected target point clouds differ')
    started = time.monotonic()
    fresh.save(out/'frame.npz')
    points = obj['object_cloud'].points
    current_cloud = observed_object_cloud(fresh, target_mask)
    excluded, _ = target_exclusion_mask(fresh, target_mask, target_points=current_cloud.points)
    excluded |= RobotGeometry(str(robot)).observation_mask(fresh)
    np.save(out/'excluded.npy', excluded, allow_pickle=False)
    np.savez_compressed(out/'object.npz', points=points, current_points=current_cloud.points, mask=target_mask,
                        meta=json.dumps(fresh.meta), point_cloud=json.dumps(obj['object_cloud'].report))
    atomic_json(out/'prepared-plan.json', plan)
    ensure_service()
    mapped = rpc(dict(action='map', frame=str((out/'frame.npz').resolve()),
        out=str((out/'map').resolve()), excluded=str((out/'excluded.npy').resolve()), save_tsdf=True))
    checked = rpc(dict(action='validate', robot=str(Path(robot).resolve()),
        frame=str((out/'frame.npz').resolve()), map=str((out/'map/map.npz').resolve()),
        plan=str((out/'prepared-plan.json').resolve()), object=str((out/'object.npz').resolve()),
        transform=np.asarray(transform).tolist()))
    if checked['ok'] is not True:
        raise ValueError('Prepared path failed current scene collision validation')
    old_observation = plan.get('observation', {})
    plan = copy.deepcopy(plan)
    # Refresh observation only after current target AND all-link/gripper checks.
    plan['observation'] = fresh.meta
    plan['gripper_collision_check'] = checked['gripper']
    plan['gripper_collision_checked'] = checked['gripper']['ok']
    plan['lookahead'] = dict(reused=True, source_scene=candidate['scene'],
        source_plan=str(prepared/'plan.json'), original_observation=old_observation,
        target_validation=target_check, trajectory_validation=checked['trajectory'],
        current_target_cloud=current_cloud.report, current_gripper_check=checked['current_gripper'])
    atomic_json(out/'plan.json', plan)
    atomic_json(out/'gripper-collision.json', checked['gripper'])
    atomic_json(out/'object-cloud.json', obj['object_cloud'].report)
    np.savez_compressed(out/'grasps.npz', **_read_arrays(prepared/'grasps.npz'))
    # Preserve review-run/export's candidate layout while keeping the current
    # validated plan and observation at the canonical execution paths.
    candidate_out = out/'candidates/000'
    candidate_out.mkdir(parents=True)
    for name in ('candidate-selection.json', 'planning-diagnostics.json', 'planning-error.json', 'raw-grasps.npz'):
        source = prepared/'candidates/000'/name
        if source.is_file():
            shutil.copyfile(source, candidate_out/name)
            if name == 'candidate-selection.json':
                shutil.copyfile(source, out/name)
    for name in ('plan.json', 'object.npz', 'object-cloud.json', 'grasps.npz', 'gripper-collision.json'):
        shutil.copyfile(out/name, candidate_out/name)
    selected = {key: value for key, value in obj.items() if key not in ('points', 'mask', 'object_cloud')}
    selection = dict(mode='text', prompt=load_json(prepared/'selection.json').get('prompt', 'object'),
                     candidates=[selected], attempts=[dict(index=0, success=True)], selected_index=0,
                     initial_sam3_reused=True)
    atomic_json(out/'selection.json', selection)
    publish_current_review(fresh, obj, target_mask, out, object_confidence)
    result = dict(success=True, selection=selection, prepared_scene=candidate['scene'],
        lookahead=plan['lookahead'], planning_service=checked.get('service'),
        runtime=dict(mapping=mapped['service']),
        timings_s=dict(pipeline_total=time.monotonic()-started))
    from .run_resources import defer_review
    defer_review('review', output=str((out/'review').resolve()),
                 map_path=str((out/'map/map.npz').resolve()), grasps_path=str((out/'grasps.npz').resolve()))
    defer_review('review', output=str((out/'review').resolve()), plan_path=str((out/'plan.json').resolve()))
    atomic_json(out/'pipeline.json', result)
    return result


def _read_arrays(path):
    with np.load(path, allow_pickle=False) as data:
        return {key: data[key].copy() for key in data.files}


def publish_current_review(frame, obj, mask, out, confidence):
    """Show the fresh image with the depth-verified original SAM3 target."""
    from .prompt_review import publish_prompt_review
    from .segmentation import RgbDepthProjection
    projection = RgbDepthProjection(frame)
    keep = projection.visible & mask[projection.depth_uv[:, 1], projection.depth_uv[:, 0]]
    uv = projection.rgb_uv[keep]
    rgb_mask = np.zeros(projection.rgb.shape[:2], bool)
    rgb_mask[uv[:, 1], uv[:, 0]] = True
    display = dict(obj, source_index=0)
    score = obj.get('sam3', {}).get('score', 1.)
    details = dict(prompt=obj.get('sam3', {}).get('prompt', 'object'),
                   confidence=confidence, rejected=[], initial_sam3_reused=True)
    publish_prompt_review(out, projection.rgb, rgb_mask[None], np.array([score]),
                          [display], details, exclusion=projection.exclusion)
    review = load_json(out/'prompt-review.json')
    atomic_json(out/'prompt-review.json', dict(review, initial_sam3_reused=True))


class LookaheadPlanner:
    def __init__(self, root, out, *, retain_runtime=False):
        self.root, self.out = Path(root), Path(out)
        self.retain_runtime = retain_runtime
        self.process = self.log = None
        self.job = None
        self.counter = 0

    def start(self, scene_path, excluded_centers, *, scene_index=None, target_binding=None, **options):
        if self.process is not None:
            raise RuntimeError('Previous lookahead result has not been consumed')
        if scene_index is not None and type(scene_index) is not int:
            raise ValueError('Lookahead scene index must be an integer')
        scene = load_json(Path(scene_path))
        excluded = np.asarray(excluded_centers, float).reshape(-1, 3)
        if target_binding is not None:
            from .frozen_target import validate_reviewed_target
            validate_reviewed_target(target_binding)
            if (Path(target_binding['scene']).resolve() != Path(scene_path).resolve()
                    or target_binding['scene_index'] != scene_index):
                raise ValueError('Requested lookahead index differs from reviewed target')
        target = next((obj for obj in scene.get('objects', [])
            if (scene_index is None or obj['scene_index'] == scene_index)
            and (not len(excluded) or np.min(np.linalg.norm(excluded-np.asarray(obj['centroid_m']), axis=1)) > .03)), None)
        if target is None:
            return dict(started=False, reason='no_remaining_initial_target')
        directory = self.out/'lookahead'/f'{self.counter:03}'
        self.counter += 1
        directory.mkdir(parents=True)
        request = dict(scene=str(Path(scene_path).resolve()), scene_index=target['scene_index'], **options)
        if target_binding is not None:
            request['target_binding'] = copy.deepcopy(target_binding)
        atomic_json(directory/'request.json', request)
        self.job = directory
        self.log = (directory/'worker.log').open('w')
        env = dict(os.environ, PYTHONUNBUFFERED='1', PYTHONDONTWRITEBYTECODE='1',
                   OMP_NUM_THREADS='1', OPENBLAS_NUM_THREADS='1')
        env['PYTHONPATH'] = str(self.root/'src')
        try:
            self.process = subprocess.Popen([sys.executable, '-u', '-m', 'capstone_curobo.lookahead',
                '--worker', str((directory/'request.json').resolve())],
                stdin=subprocess.DEVNULL, stdout=self.log, stderr=self.log, env=env)
        except BaseException:
            self.log.close()
            self.log = None
            raise
        return dict(started=True, target=target['centroid_m'], scene_index=target['scene_index'],
                    directory=str(directory.resolve()), pid=self.process.pid)

    def take(self, *, wait=True):
        if self.process is None:
            return None
        if not wait and self.process.poll() is None:
            return None
        self.process.wait(timeout=300.)
        result = load_json(self.job/'result.json')
        code = self.process.returncode
        self.process = None
        self.log.close()
        self.log = None
        return result if code == 0 and result.get('ready') is True else None

    def close(self, *, cancel=False):
        if self.process is None:
            return
        try:
            running = self.process.poll() is None
            if running:
                self.process.terminate()
            try:
                self.process.wait(timeout=10.)
            except subprocess.TimeoutExpired:
                self.process.kill()
                self.process.wait(timeout=5.)
            if running:
                from .gpu_clock import drain_gpu_requests, wait_for_gpu_idle
                drain = drain_gpu_requests if self.retain_runtime else wait_for_gpu_idle
                drain(cancel=True)
                atomic_json(self.job/'result.json', dict(ready=False, cancelled=True,
                    reason='Run ended before the lookahead was consumed',
                    robot_commands_sent=False, camera_opened=False, can_opened=False))
        finally:
            self.process = None
            if self.log is not None:
                self.log.close()
                self.log = None


def work(request_path):
    from .app import prepare_runtime
    from .runtime_client import require_gpu_clock_limit
    from .pipeline import preview_pipeline
    os.nice(5)
    started = time.monotonic()
    request_path = Path(request_path)
    request = load_json(request_path)
    out = request_path.parent/'pipeline'
    out.mkdir()
    try:
        require_gpu_clock_limit()
        prepare_runtime()
        scene, objects = load_objects(request['scene'], [request['scene_index']])
        if request.get('target_binding') is not None:
            from .frozen_target import validate_reviewed_target
            validate_reviewed_target(request['target_binding'])
            if (Path(request['scene']).resolve() != Path(request['target_binding']['scene']).resolve()
                    or request['scene_index'] != request['target_binding']['scene_index']):
                raise ValueError('Lookahead worker target binding mismatch')
        if len(objects) != 1:
            raise ValueError('Lookahead target is missing')
        frame = DepthFrame.load(scene['frame'])
        options = request['options']
        result = preview_pipeline(frame, out, Path(request['assets']), robot=Path(request['robot']),
            q=request['q'], graspbase_to_tool=np.asarray(request['transform'], np.float32),
            fast=options['fast'], threshold=options['threshold'], stop_after=options['stop_after'],
            prompt=options['prompt'], max_width_m=options['max_width_m'],
            object_confidence=options['object_confidence'], prepared_objects=objects,
            use_runtime=options['use_runtime'], render_artifacts=False)
        if not result.get('success'):
            raise ValueError('Lookahead did not produce a valid plan')
        atomic_json(request_path.parent/'result.json', dict(ready=True,
            pipeline=str(out.resolve()), scene=request['scene'], scene_index=request['scene_index'],
            **(dict(target_binding=request['target_binding']) if request.get('target_binding') is not None else {}),
            elapsed_s=time.monotonic()-started, robot_commands_sent=False, camera_opened=False, can_opened=False))
    except BaseException as error:
        atomic_json(request_path.parent/'result.json', dict(ready=False,
            error=f'{type(error).__name__}: {error}', elapsed_s=time.monotonic()-started,
            robot_commands_sent=False, camera_opened=False, can_opened=False))
        raise
    finally:
        torch = sys.modules.get('torch')
        if torch is not None and torch.cuda.is_initialized():
            torch.cuda.synchronize()


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--worker', type=Path, required=True)
    args = parser.parse_args()
    work(args.worker)


if __name__ == '__main__':
    main()
