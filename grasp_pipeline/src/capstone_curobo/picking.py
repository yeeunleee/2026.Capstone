"""RGB-D capture, grasp preview and explicit, validated execution."""
from __future__ import annotations
import json
import math
from pathlib import Path
import time
import tomllib
import numpy as np
from .calibration import import_in_base, load_handeye, check_handeye_offsets
from .capture import capture_snapshot
from .execution import dispatch, PHASES
from .frames import rigid_transform
from .physical import digest, joint_offsets, model_context
from .pipeline import preview_pipeline
from .review import render_depth, save_snapshot_rgb
from .diagnostics import atomic_json, progress
from .candidate_selection import NO_SCORE_THRESHOLD
from .stationary import require_stationary
from .motion_settings import load_motion_settings
from .dropping import prepare_drop_target, validate_drop_request
from .sam3_runtime import DEFAULT_OBJECT_CONFIDENCE
from .run_resources import current_run, defer_review, release_reviews, run_scoped


class TargetOutsideRange(ValueError):
    def __init__(self, distance_m, limit_m):
        self.distance_m = distance_m
        super().__init__(f'파지 대상까지 차체 기준 {distance_m * 100:.1f}cm입니다. {limit_m * 100:g}cm 이내에서 다시 확인하세요.')


@run_scoped
def pick_rgbd(root: Path, out: Path, *, box=None, setup_path: Path, handeye_path: Path,
              robot: Path, mobile_config: Path, snapshot: Path | None = None,
              seed=None, support_z=None, fast=False, threshold=NO_SCORE_THRESHOLD,
              move=False, stop_after='grasp', max_age=30., interactive=False,
              closing_noise_tolerant=False, drop_bin=None, drop_pose_file=None,
              prompt=None, object_confidence=DEFAULT_OBJECT_CONFIDENCE, pick_all=False, max_picks=100,
              max_object_attempts=2, park_pose_file=None, return_to_park=False,
              exclusion_regions=(), skip_centers=(), allow_empty=False, use_runtime=False,
              lookahead=True, _on_plan_ready=None, _prepared_candidate=None, target_mask=None, reviewed_target=None,
              max_target_range_m=None, _allow_partial_reviewed_target=False) -> dict:
    """Never enable hardware unless move=True and all existing checks pass.

    The caller creates a fresh output directory and prepares the GPU runtime.
    A single device profile is used for both capture and execution.
    """
    if target_mask is not None and (snapshot is None or pick_all or interactive or box is not None
                                    or seed is not None or prompt is not None or _prepared_candidate is not None or reviewed_target is not None):
        raise ValueError('A reviewed target requires its saved snapshot and exclusive single-object selection')
    if reviewed_target is not None and (snapshot is None or pick_all or interactive or box is not None
                                       or seed is not None or prompt is not None):
        raise ValueError('A classified scene target requires exclusive single-object snapshot selection')
    if max_target_range_m is not None and (reviewed_target is None or not math.isfinite(max_target_range_m)
                                          or max_target_range_m <= 0):
        raise ValueError('A positive target range limit requires a classified scene target')
    if pick_all:
        from .batch import pick_all_rgbd
        return pick_all_rgbd(root, out, setup_path=setup_path, handeye_path=handeye_path,
            robot=robot, mobile_config=mobile_config, snapshot=snapshot, box=box, seed=seed,
            support_z=support_z, fast=fast, threshold=threshold, move=move, stop_after=stop_after,
            max_age=max_age, interactive=interactive, closing_noise_tolerant=closing_noise_tolerant,
            drop_bin=drop_bin, drop_pose_file=drop_pose_file, prompt='object' if prompt is None else prompt,
            object_confidence=object_confidence, max_picks=max_picks,
            max_object_attempts=max_object_attempts, park_pose_file=park_pose_file,
            lookahead=lookahead,
            **(dict(use_runtime=True) if use_runtime else {}))
    started = time.monotonic()
    report = {'status': 'running', 'motion_requested': move, 'stop_after': stop_after,
              'completed_stages': [], 'output_dir': str(out.resolve()), 'drop_bin': drop_bin}
    report['postprocessing'] = dict(manifest=str(current_run().reviews.manifest))
    stage = 'preflight'
    progress(out, stage, robot=str(robot), motion_requested=move)
    try:
        report['motion_settings'] = load_motion_settings().record()
        if drop_bin is not None:
            validate_drop_request(drop_bin, stop_after)
        elif drop_pose_file is not None:
            raise ValueError('--drop-pose-file requires --drop-bin')
        if interactive and box is not None:
            raise ValueError('--select and --box cannot be combined')
        if prompt is not None:
            if not isinstance(prompt, str) or not prompt.strip():
                raise ValueError('Text prompt must not be empty')
            if interactive or box is not None or seed is not None:
                raise ValueError('--prompt cannot be combined with click selection, --box or --seed')
            if not np.isfinite(object_confidence) or not 0 < object_confidence < 1:
                raise ValueError('Object confidence must be within (0, 1)')
        if return_to_park and drop_bin is None:
            raise ValueError('Return to park requires --drop-bin')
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
        if not np.isfinite(threshold) or not (threshold == -1 or 0 <= threshold <= 1):
            raise ValueError('--threshold must be -1 (disabled) or within [0, 1]')
        if support_z is not None and not np.isfinite(support_z):
            raise ValueError('--support-z must be finite')
        report.update(selection_mode='reviewed' if target_mask is not None or reviewed_target is not None else 'text' if prompt is not None else 'interactive' if interactive else 'automatic' if box is None else 'manual',
                      box=None if box is None else list(box), seed=None if seed is None else list(seed),
                      support_z=support_z, threshold=threshold, native_fast=fast, max_age_s=max_age,
                      closing_noise_tolerant=closing_noise_tolerant)
        if prompt is not None:
            report.update(prompt=prompt, object_confidence=object_confidence)
        setup_path, handeye_path, robot, mobile_config = (
            Path(p).resolve() for p in (setup_path, handeye_path, robot, mobile_config))
        setup = json.loads(setup_path.read_text())
        handeye = load_handeye(handeye_path)
        check_handeye_offsets(handeye, setup)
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

        drop_options = {}
        if drop_bin is not None:
            stage = 'drop-preflight'
            target = prepare_drop_target(root, drop_bin, context, config, pose_file=drop_pose_file)
            target_path = out/'drop-target.json'
            atomic_json(target_path, target)
            drop_options['drop_target'] = target_path
            report['drop_target'] = str(target_path.resolve())
            report['completed_stages'].append(stage)

        if return_to_park:
            from .returning import prepare_park_target
            stage = 'return-preflight'
            park_record = prepare_park_target(root, config, context, pose_file=park_pose_file)
            park_path = out/'park-target.json'
            atomic_json(park_path, park_record)
            drop_options['park_target'] = park_path
            report['park_target'] = str(park_path.resolve())
            report['completed_stages'].append(stage)

        if use_runtime:
            from .runtime_service import start_runtime
            stage = 'runtime-ready'
            progress(out, stage)
            report['runtime'] = start_runtime(robot, fast=fast)
            report.setdefault('timings_s', {})['runtime_ready'] = report['runtime']['startup_s']
            report['completed_stages'].append(stage)

        stage = 'capture' if snapshot is None else 'snapshot'
        capture_started = time.monotonic()
        progress(out, stage, robot=str(robot), motion_requested=move)
        if snapshot is None:
            capture_out = out/'capture'
            capture_out.mkdir()
            capture_options = {'save_history': True} if closing_noise_tolerant else {}
            snapshot = capture_snapshot(root, capture_out, with_robot=True, mobile_config=mobile_config,
                                        **capture_options)
        else:
            snapshot = Path(snapshot).resolve()
        report['snapshot'] = str(snapshot)
        report.setdefault('timings_s', {})['capture'] = time.monotonic()-capture_started
        capture_status = snapshot.parent/'worker_status.json'
        if capture_status.is_file():
            captured = json.loads(capture_status.read_text())
            report['capture_runtime'] = {key: captured[key] for key in
                ('camera_resident', 'reused', 'can_released', 'frames', 'captures', 'timings_s', 'firmware_limits') if key in captured}
        report['completed_stages'].append(stage)

        stage = 'import'
        progress(out, stage, robot=str(robot))
        fk_path = (Path(handeye['fk_urdf_path']) if handeye.get('fk_backend') == 'urdf'
                   else root.parent/'rgbd_capture/models/piper_mdh.json')
        frame = import_in_base(snapshot, handeye_path, fk_path, setup)
        require_stationary(frame.meta)
        if closing_noise_tolerant:
            history_out = out/'closing-history'
            history_out.mkdir()
            paths = []
            for source in sorted(snapshot.parent.glob('history/*.npz')):
                try:
                    earlier = import_in_base(source, handeye_path, fk_path, setup)
                    target = history_out/source.name
                    earlier.save(target)
                    paths.append(str(target.resolve()))
                except (ValueError, OSError):
                    continue
            frame.meta['closing_history_files'] = paths
        frame.save(out/'base-frame.npz')
        if not defer_review('snapshot_rgb', snapshot=str(snapshot.resolve()), output=str((out/'rgb.png').resolve())):
            save_snapshot_rgb(out/'rgb.png', snapshot)
        h, w = frame.depth_m.shape
        if box is not None and (x1 > w or y1 > h):
            raise ValueError(f'--box must fit the native depth image ({w}x{h})')
        if not defer_review('depth', frame=str((out/'base-frame.npz').resolve()),
                            output=str((out/'depth.png').resolve()), box=box, seed=seed):
            render_depth(out/'depth.png', frame, box=box, seed=seed)
        report['completed_stages'].append(stage)

        reviewed_object = None
        if max_target_range_m is not None:
            stage = 'reviewed-target-validation'
            from .frozen_target import resolve_reviewed_target
            reviewed_object, validation = resolve_reviewed_target(reviewed_target, frame, drop_bin=drop_bin)
            distance_m = math.hypot(*reviewed_object['centroid_m'][:2])
            if not math.isfinite(distance_m):
                raise ValueError('파지 대상의 차체 기준 거리를 확인하지 못했습니다.')
            report['target_range'] = dict(distance_m=distance_m, limit_m=max_target_range_m)
            if distance_m > max_target_range_m:
                raise TargetOutsideRange(distance_m, max_target_range_m)
            report['reviewed_target'] = dict(binding=reviewed_target, validation=validation)
            report['completed_stages'].append(stage)

        stage = 'pipeline'
        progress(out, stage, robot=str(robot))
        pipeline_out = out/'pipeline'
        pipeline_out.mkdir()
        prompt_options = (dict(prompt=prompt, object_confidence=object_confidence,
            exclusion_regions=exclusion_regions, skip_centers=skip_centers, allow_empty=allow_empty)
            if prompt is not None else {})
        pipeline_report = None
        if _prepared_candidate is not None:
            from .lookahead import reuse_candidate
            stage = 'lookahead_validate'
            progress(out, stage)
            checked_at = time.monotonic()
            try:
                if reviewed_target is not None:
                    from .frozen_target import validate_reviewed_target
                    validate_reviewed_target(reviewed_target, drop_bin=drop_bin, candidate=_prepared_candidate)
                pipeline_report = reuse_candidate(_prepared_candidate, frame, pipeline_out, robot, transform,
                                                   object_confidence=object_confidence)
                if reviewed_target is not None and reviewed_object is None:
                    report['reviewed_target'] = dict(binding=reviewed_target,
                        validation=pipeline_report['lookahead']['target_validation'])
                    report['completed_stages'].append('reviewed-target-validation')
                report['lookahead'] = dict(reused=True, validation_s=time.monotonic()-checked_at,
                                           source=_prepared_candidate['pipeline'])
            except (ValueError, RuntimeError, OSError, KeyError, TypeError, IndexError) as error:
                report['lookahead'] = dict(reused=False, reason=str(error),
                                           validation_s=time.monotonic()-checked_at)
                atomic_json(out/'lookahead-rejected.json', report['lookahead'])
                # Keep the failed cached validation for audit; normal planning
                # receives a new directory and the same fresh observation.
                pipeline_report = None
                pipeline_out.rename(out/'lookahead-rejected')
                pipeline_out.mkdir()
        if pipeline_report is None:
            if reviewed_target is not None and reviewed_object is None:
                stage = 'reviewed-target-validation'
                from .frozen_target import resolve_reviewed_target
                reviewed_object, validation = resolve_reviewed_target(reviewed_target, frame, drop_bin=drop_bin,
                                                                      allow_partial=_allow_partial_reviewed_target)
                report['reviewed_target'] = dict(binding=reviewed_target, validation=validation)
                report['completed_stages'].append(stage)
            stage = 'pipeline'
            pipeline_report = preview_pipeline(frame, pipeline_out, root/'assets', box=box, seed=seed,
                         support_z=support_z, robot=robot, graspbase_to_tool=transform,
                         fast=fast, threshold=threshold, max_width_m=context.get('aperture_m', .08),
                         interactive=interactive, closing_noise_tolerant=closing_noise_tolerant,
                         stop_after=stop_after, **prompt_options,
                         **(dict(target_mask=target_mask) if target_mask is not None else {}),
                         **(dict(prepared_objects=[reviewed_object]) if reviewed_object is not None else {}),
                         **(dict(export_objects=True) if _on_plan_ready is not None and reviewed_target is None else {}),
                         **(dict(use_runtime=True) if use_runtime else {}))
        if 'selection' in pipeline_report:
            report['selection'] = pipeline_report['selection']
        report.setdefault('timings_s', {})['pipeline'] = pipeline_report.get('timings_s', {}).get('pipeline_total')
        if pipeline_report.get('status') in ('empty', 'unpickable'):
            report['status'] = pipeline_report['status']
            report['completed_stages'].append(stage)
            return report
        report['plan'] = str((pipeline_out/'plan.json').resolve())
        report['completed_stages'].append(stage)

        stage = 'execution-check'
        progress(out, stage)
        check = dispatch(root, pipeline_out/'plan.json', robot, stop_after=stop_after,
                         max_age=max_age, mobile_config=mobile_config, **drop_options)
        (out/'execution-check.json').write_text(json.dumps(check, indent=2, allow_nan=False)+'\n')
        report['execution_check'] = check
        release_reviews()
        report.setdefault('timings_s', {})['before_motion'] = time.monotonic()-started
        report['completed_stages'].append(stage)
        if not move:
            report['status'] = 'preview'
            return report
        if not check['ready']:
            report['status'] = 'blocked'
            raise ValueError('Motion blocked: '+'; '.join(check['reasons']))

        if _on_plan_ready is not None and (reviewed_target is not None or pipeline_report.get('prepared_scene')):
            try:
                report['lookahead_next'] = _on_plan_ready(pipeline_report)
            except (ValueError, RuntimeError, OSError) as error:
                report['lookahead_next'] = dict(started=False, error=str(error))

        stage = 'execute'
        progress(out, stage, motion_requested=True)
        report['execution_log'] = str((out/'execution.json').resolve())
        # Dispatch and the worker recheck model, freshness and feedback. Do not
        # upgrade calibration or closing/held-object collision flags here.
        report['execution'] = dispatch(root, pipeline_out/'plan.json', robot, move=True,
                                       stop_after=stop_after, max_age=max_age,
                                       mobile_config=mobile_config, out=out/'execution.json', **drop_options)
        report['completed_stages'].append(stage)
        if drop_bin is not None:
            completed_drop = report['execution'].get('drop') or {}
            if (completed_drop.get('status') != 'completed' or completed_drop.get('target_reached') is not True
                    or completed_drop.get('gripper_opened') is not True):
                raise ValueError('Pick execution did not confirm basket arrival and gripper opening')
            report['drop'] = completed_drop
            report['completed_stages'].extend(['retreat', 'drop'])
        if return_to_park:
            returned = report['execution'].get('return') or {}
            if returned.get('target_reached') is not True or returned.get('gripper_opened') is not True:
                raise ValueError('Pick execution did not confirm return to the observation pose')
            report['return'] = returned
            report['completed_stages'].append('return')
        report['status'] = 'completed'
        return report
    except BaseException as exc:
        if report['status'] != 'blocked':
            report['status'] = 'interrupted' if isinstance(exc, KeyboardInterrupt) else 'failed'
        report.update(failed_stage=stage, error=f'{type(exc).__name__}: {exc}')
        raise
    finally:
        report['elapsed_s'] = time.monotonic()-started
        atomic_json(out/'pick.json', report)
        progress(out, report['status'], failed_stage=report.get('failed_stage'), error=report.get('error'))
