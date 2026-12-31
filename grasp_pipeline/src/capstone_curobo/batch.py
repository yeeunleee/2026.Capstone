"""Pick/drop/park with a fresh observation and one revalidated lookahead target."""
from __future__ import annotations

from pathlib import Path
import time
import tomllib

import numpy as np

from .diagnostics import atomic_json, load_json, progress
from .dropping import prepare_drop_target, validate_drop_request
from .physical import model_context
from .pipeline import ObjectPlanningError
from .prompt_objects import basket_exclusion
from .returning import prepare_park_target
from .sam3_runtime import DEFAULT_OBJECT_CONFIDENCE
from .run_resources import current_run, run_scoped


def _remember(history, center, *, selected=False):
    center = np.asarray(center, float)
    if center.shape != (3,) or not np.isfinite(center).all():
        raise ValueError('Batch object identity requires a finite base-frame center')
    for entry in history:
        if np.linalg.norm(np.asarray(entry['centroid_m'])-center) <= .03:
            break
    else:
        entry = dict(centroid_m=center.tolist(), attempts=0, picks=0, failures=0)
        history.append(entry)
    entry['attempts'] += 1
    entry['picks' if selected else 'failures'] += 1


def _observe_inventory(inventory, candidates, cycle):
    """Keep unseen, unprocessed objects pending across short detection misses."""
    observed_ids, used = [], set()
    for candidate in candidates:
        center = np.asarray(candidate['centroid_m'], float)
        if center.shape != (3,) or not np.isfinite(center).all():
            raise ValueError('Object inventory requires finite base-frame XYZ centers')
        matches = [(float(np.linalg.norm(np.asarray(entry['centroid_m'])-center)), index)
                   for index, entry in enumerate(inventory) if index not in used]
        distance, index = min(matches, default=(float('inf'), len(inventory)))
        if distance > .03:
            index = len(inventory)
            inventory.append(dict(target_id=index, first_seen_cycle=cycle))
        inventory[index].update(centroid_m=center.tolist(), candidate=candidate,
                                status='pending', last_seen_cycle=cycle)
        used.add(index)
        observed_ids.append(index)
    return observed_ids


@run_scoped
def pick_all_rgbd(root: Path, out: Path, *, max_picks=100, max_object_attempts=2,
                  park_pose_file=None, lookahead=True, **options):
    from .picking import pick_rgbd
    started = time.monotonic()
    out = Path(out)
    report = dict(status='running', mode='pick_all', prompt=options.get('prompt'),
                  motion_requested=options.get('move', False), picked_count=0, cycles=[],
                  object_history=[], target_inventory=[], empty_observations=0, output_dir=str(out.resolve()))
    current = None

    def publish(stage):
        report['elapsed_s'] = time.monotonic()-started
        report['remaining_objects'] = [dict(entry['candidate'], target_id=entry['target_id'])
            for entry in report['target_inventory'] if entry['status'] == 'pending']
        atomic_json(out/'batch.json', report)
        atomic_json(out/'pick.json', report)
        progress(out, stage, active_cycle=report.get('active_cycle'), picked_count=report['picked_count'])

    try:
        if type(max_picks) is not int or not 1 <= max_picks <= 1000:
            raise ValueError('--max-picks must be within [1, 1000]')
        if type(max_object_attempts) is not int or not 1 <= max_object_attempts <= 10:
            raise ValueError('--max-object-attempts must be within [1, 10]')
        if options.get('interactive') or options.get('box') is not None or options.get('seed') is not None:
            raise ValueError('--all requires text selection; do not combine with --select, --box or --seed')
        if options.get('drop_bin') is None:
            raise ValueError('--all requires --drop-bin left or right')
        validate_drop_request(options['drop_bin'], options.get('stop_after', 'grasp'))
        if options.get('snapshot') is not None and options.get('move'):
            raise ValueError('--all --move requires fresh captures; --snapshot is for --no-move preview only')
        prompt = options.get('prompt')
        if not isinstance(prompt, str) or not prompt.strip():
            raise ValueError('Text prompt must not be empty')
        confidence = options.get('object_confidence', DEFAULT_OBJECT_CONFIDENCE)
        if not np.isfinite(confidence) or not 0 < confidence < 1:
            raise ValueError('Object confidence must be within (0, 1)')
        context = model_context(Path(options['robot']))
        if context is None:
            raise ValueError('Requires a physical model; run build-physical first')
        config = tomllib.loads(Path(options['mobile_config']).read_text())
        drop = prepare_drop_target(root, options['drop_bin'], context, config,
                                   pose_file=options.get('drop_pose_file'))
        park = prepare_park_target(root, config, context, pose_file=park_pose_file)
        # Freeze both taught poses for the entire batch, including every worker.
        atomic_json(out/'drop-pose.json', drop['pose'])
        atomic_json(out/'park-target.json', park)
        regions = basket_exclusion(root, park['tray_yaw_deg'])
        options.update(drop_pose_file=out/'drop-pose.json', park_pose_file=out/'park-target.json',
                       return_to_park=True, allow_empty=True, exclusion_regions=regions,
                       object_confidence=confidence)
        report.update(max_picks=max_picks, max_object_attempts=max_object_attempts,
                      lookahead=bool(lookahead and options.get('move')),
                      object_confidence=confidence,
                      empty_confirmations=2, exclusion_regions=regions,
                      park_target=str((out/'park-target.json').resolve()),
                      drop_target=str((out/'drop-pose.json').resolve()))
        ahead = None
        if lookahead and options.get('move'):
            from .lookahead import LookaheadPlanner
            ahead = LookaheadPlanner(root, out)
            current_run().lookahead = ahead

            def start_next(pipeline):
                if report['picked_count']+1 >= max_picks:
                    return dict(started=False, reason='max_picks_reached')
                selection = pipeline['selection']
                chosen = selection['candidates'][selection['selected_index']]
                excluded = [entry['centroid_m'] for entry in report['target_inventory']
                            if entry['status'] == 'dropped']
                excluded += [entry['centroid_m'] for entry in report['object_history']
                             if entry['attempts'] >= max_object_attempts]
                excluded.append(chosen['centroid_m'])
                q = np.asarray(park['joints_rad'])+np.asarray(context.get('joint_offsets_rad', [0.]*6))
                return ahead.start(pipeline['prepared_scene'], excluded,
                    assets=str((Path(root)/'assets').resolve()), robot=str(Path(options['robot']).resolve()),
                    q=q.tolist(), transform=context['T_graspbase_tool'],
                    options=dict(fast=options.get('fast', False), threshold=options.get('threshold', -1.),
                        stop_after=options.get('stop_after', 'grasp'), prompt=prompt,
                        max_width_m=context.get('aperture_m', .08), object_confidence=confidence,
                        use_runtime=options.get('use_runtime', False)))

            options['_on_plan_ready'] = start_next
        publish('preflight')
        for index in range(max_picks+2):
            cycle_out = out/'cycles'/f'{index:03}'
            cycle_out.mkdir(parents=True)
            current = dict(index=index, path=str(cycle_out.relative_to(out)), status='running')
            report['cycles'].append(current)
            report['active_cycle'] = current['path']
            options['skip_centers'] = [entry['centroid_m'] for entry in report['object_history']
                                       if entry['attempts'] >= max_object_attempts]
            publish('capture')
            try:
                if ahead is not None:
                    publish('lookahead_wait')
                    progress(cycle_out, 'lookahead_wait')
                    wait_started = time.monotonic()
                    candidate = ahead.take()
                    current['lookahead_wait_s'] = time.monotonic()-wait_started
                    if candidate is not None:
                        options['_prepared_candidate'] = candidate
                    else:
                        options.pop('_prepared_candidate', None)
                result = pick_rgbd(root, cycle_out, **options)
            except ObjectPlanningError as exc:
                current.update(status='unpickable', error=str(exc))
                report.update(status='incomplete', reason='no_feasible_grasp', error=str(exc))
                current['selection'] = load_json(cycle_out/'pipeline/selection.json')
                _observe_inventory(report['target_inventory'], current['selection'].get('candidates', []), index)
                return report
            current['status'] = result['status']
            selection = result.get('selection') or load_json(cycle_out/'pipeline/selection.json')
            current['selection'] = selection
            observed_ids = _observe_inventory(report['target_inventory'], selection.get('candidates', []), index)
            current['observed_target_ids'] = observed_ids
            if not options.get('move'):
                report.update(status='preview', reason='one_fresh_scene_preview_only')
                return report
            if result['status'] == 'empty':
                report['empty_observations'] += 1
                if report['empty_observations'] >= 2:
                    if not report['target_inventory']:
                        report.update(status='incomplete', reason='no_initial_detections',
                            message='대상을 찾지 못했습니다. 빈 장면이나 전체 처리 완료가 확인된 것은 아닙니다. '
                                    'objects.png와 --object-confidence를 확인하세요.')
                    elif any(entry['status'] == 'pending' for entry in report['target_inventory']):
                        report.update(status='incomplete', reason='previous_targets_missing',
                            message='이전에 검출한 미처리 대상이 다시 검출되지 않아 종료합니다. 남은 대상 목록을 확인하세요.')
                    else:
                        report.update(status='completed', reason='two_fresh_empty_observations')
                    return report
                continue
            report['empty_observations'] = 0
            if result['status'] == 'unpickable':
                report.update(status='incomplete', reason='object_attempt_limit')
                return report
            if result['status'] != 'completed':
                raise ValueError(f"Batch cycle did not complete: {result['status']}")
            returned, dropped = result.get('return') or {}, result.get('drop') or {}
            if (returned.get('target_reached') is not True or returned.get('gripper_opened') is not True
                    or dropped.get('status') != 'completed' or dropped.get('target_reached') is not True
                    or dropped.get('gripper_opened') is not True):
                raise ValueError('Batch requires confirmed drop and observation-pose return before recapture')
            selected = selection.get('selected_index')
            if type(selected) is not int or not 0 <= selected < len(selection.get('candidates', [])):
                raise ValueError('Completed cycle is missing its selected object identity')
            target = selection['candidates'][selected]
            current['target'] = target
            inventory_target = report['target_inventory'][observed_ids[selected]]
            inventory_target.update(status='dropped', dropped_cycle=index)
            for attempt in selection.get('attempts', []):
                if attempt.get('success') is False and 'centroid_m' in attempt:
                    _remember(report['object_history'], attempt['centroid_m'])
            _remember(report['object_history'], target['centroid_m'], selected=True)
            report['picked_count'] += 1
            publish('return')
            if report['picked_count'] >= max_picks:
                report.update(status='incomplete', reason='max_picks_reached')
                return report
        report.update(status='incomplete', reason='cycle_limit')
        return report
    except BaseException as exc:
        report.update(status='interrupted' if isinstance(exc, KeyboardInterrupt) else 'failed',
                      error=f'{type(exc).__name__}: {exc}')
        if current is not None and current['status'] == 'running':
            current.update(status=report['status'], error=report['error'])
        raise
    finally:
        publish(report['status'])
