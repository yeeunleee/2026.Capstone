"""Semantic decisions precede motion; original lookahead overlaps the next plan.

The background worker receives an explicit scene index AND an immutable semantic
binding. It has no camera/CAN access. Fresh captures revalidate known targets;
only new or unidentifiable surfaces need another classifier call.
"""
from pathlib import Path
import time


MAX_OBSERVATION_AGE_S = 120.
MAX_POST_DROP_RETRIES = 2
MAX_BATCH_STEPS = 560


def run_batch(root, out, profile, context, park, report, pinned, *, move, snapshot,
              max_picks, confidence, intent, model, classifier_timeout, use_runtime,
              lookahead, observer, capture, classifier, match_inventory, memory_dir):
    import numpy as np
    from capstone_curobo.diagnostics import atomic_json
    from capstone_curobo.physical import digest
    from capstone_curobo.picking import pick_rgbd
    from capstone_curobo.pipeline import ObjectPlanningError
    from capstone_curobo.lookahead import LookaheadPlanner
    from capstone_curobo.frozen_target import (bind_reviewed_target, resolve_reviewed_target,
                                              ReviewedTargetChanged)
    from capstone_curobo.prompt_objects import basket_exclusion
    from capstone_curobo.run_resources import current_run
    from object_memory import ObjectMemory

    regions = basket_exclusion(root, park['tray_yaw_deg'])
    ahead = LookaheadPlanner(root, out, retain_runtime=True) if move and lookahead else None
    resources = current_run()
    if resources is not None and ahead is not None:
        resources.lookahead = ahead
    report.update(lookahead=bool(ahead), classification_calls=0, rescans=[],
                  classification_reuse_count=0, max_post_drop_retries=MAX_POST_DROP_RETRIES)
    memory = ObjectMemory(memory_dir, out, move=move)

    def save():
        memory.update(report['inventory'])
        atomic_json(out/'sort.json', report)

    def remaining(): return [e for e in report['inventory'] if e['status'] != 'completed']
    def finish(status):
        report.update(status=status, remaining_objects=remaining()); save(); return report
    def check_pose(frame):
        if move and not np.allclose(frame.meta.get('q_capture_encoder', frame.meta['q_capture']),
                                    park['joints_rad'], atol=.075, rtol=0):
            raise ValueError('먼저 piper-arm park --move로 저장된 관측 자세에 놓아 주세요.')
    def pending():
        return [e for e in report['inventory'] if e['id'] in seen and e['status'] == 'pending'
                and e.get('binding') is not None and e['attempts'] < 2]
    def fresh_capture():
        nonlocal fresh_index
        fresh, source = capture(root, out/f'fresh-{fresh_index:03}', profile)
        fresh_index += 1
        check_pose(fresh)
        return fresh, source

    save(); needs_scan = True; empty = 0; seen = set(); scan_index = 0; fresh_index = 0
    identity_failures = 0; failed = False; record = None
    fresh = held_candidate = None
    rescan_snapshot = None
    try:
        if use_runtime:
            from capstone_curobo.runtime_service import start_runtime
            start_runtime(profile['robot'], fast=True, sam3=True)
        for _ in range(MAX_BATCH_STEPS):
            if any(digest(Path(p)) != d for p, d in pinned.items()):
                raise ValueError('로봇 프로필·보정이 변경됐습니다.')
            if needs_scan:
                fresh = None
                folder = out/f'round-{scan_index:03}'; scan_index += 1
                print(f'관측 {scan_index}: RGB-D·SAM3 전체 장면 확인', flush=True)
                frame, targets = observer(root, folder, profile, snapshot=rescan_snapshot or snapshot,
                    confidence=confidence, regions=regions, use_runtime=use_runtime)
                check_pose(frame)
                if rescan_snapshot is not None:
                    fresh = frame, rescan_snapshot
                    rescan_snapshot = None
                seen = match_inventory(report['inventory'], targets)
                record = dict(observation=str(folder/'observation.json'), count=len(targets),
                              decisions={}, classifier_target_ids=[], reused_target_ids=[], picks=[])
                report['rounds'].append(record)
                captured_at = frame.meta.get('captured_utc')
                for target in targets:
                    entry = report['inventory'][target['inventory_id']]
                    memory.remember(target, entry, captured_at=captured_at)
                save()
                if not targets:
                    empty += 1
                    if not move or empty >= 2:
                        return finish('incomplete' if remaining() else 'completed' if report['picked_count'] else 'empty')
                    continue
                empty = 0
                if len(targets) > 20:
                    raise ValueError('한 번에 20개 이하 물체로 시험해 주세요.')
                unclassified = []
                for target in targets:
                    entry = report['inventory'][target['inventory_id']]
                    if entry['status'] in ('still_present', 'recheck_required', 'retry_pending'):
                        continue
                    if entry['status'] == 'completed':
                        report['picked_count'] -= 1
                        try:
                            resolve_reviewed_target(entry['binding'], frame, drop_bin=entry['decision']['drop_bin'],
                                                    allow_partial=True)
                        except ReviewedTargetChanged as exc:
                            entry.update(status='recheck_required', recheck_reason=str(exc))
                        else:
                            entry['status'] = ('retry_pending' if entry.get('post_drop_retries', 0) < MAX_POST_DROP_RETRIES
                                               else 'still_present')
                        continue
                    binding = entry.get('binding')
                    if binding is not None:
                        try:
                            resolve_reviewed_target(binding, frame, drop_bin=entry['decision']['drop_bin'],
                                                    allow_partial=True)
                        except ReviewedTargetChanged:
                            entry.pop('binding', None)
                            memory.invalidate_identity(entry)
                            memory.remember(target, entry, captured_at=captured_at)
                        else:
                            record['reused_target_ids'].append(entry['id'])
                            report['classification_reuse_count'] += 1
                            entry['status'] = 'pending' if entry['attempts'] < 2 else 'unreachable'
                            continue
                    unclassified.append(target)
                early_fresh = None
                if unclassified:
                    print(f'{len(unclassified)}개 새/미확정 물체를 Claude로 일괄 분류', flush=True)
                    # [2026-12-09 sort speed] The pre-pick fresh capture used to start only after the
                    # Claude call (~4-5 s). It needs no semantic result, so take it while Claude runs.
                    # Planning/motion still wait for the decisions exactly as before.
                    # Backup: robot_stack/backups/sort-speed-20261209/orig/classified_batch.py
                    classify_started = time.monotonic()
                    if move and fresh is None:
                        from concurrent.futures import ThreadPoolExecutor
                        with ThreadPoolExecutor(max_workers=1) as pool:
                            job = pool.submit(classifier, folder/'scene.jpg', unclassified, intent=intent,
                                              model=model, timeout=classifier_timeout)
                            early_fresh = fresh_capture()
                            decisions = job.result()
                    else:
                        decisions = classifier(folder/'scene.jpg', unclassified, intent=intent,
                                               model=model, timeout=classifier_timeout)
                    record['classification_s'] = time.monotonic()-classify_started
                    report['classification_calls'] += 1
                    for target in unclassified:
                        entry = report['inventory'][target['inventory_id']]
                        decision = decisions[target['target_id']]
                        entry['decision'] = decision
                        entry['classification_revision'] = entry.get('classification_revision', 0) + 1
                        record['classifier_target_ids'].append(entry['id'])
                        if decision['category'] == 'unknown':
                            entry['status'] = 'unknown'; entry.pop('binding', None)
                        else:
                            entry['binding'] = bind_reviewed_target(target['scene'], target['scene_index'],
                                                                   entry['id'], decision['category'])
                            entry['status'] = 'pending' if entry['attempts'] < 2 else 'unreachable'
                for target in targets:
                    entry = report['inventory'][target['inventory_id']]
                    decision = entry['decision']; record['decisions'][entry['id']] = decision
                    print(f"  ID {entry['id']}: {decision['category']} → {decision['drop_bin'] or '건너뜀'} · {decision['reason']}", flush=True)
                if early_fresh is not None:
                    fresh = early_fresh   # [2026-12-09 sort speed] used by the first pick below
                needs_scan = False; save()

            retries = [e for e in report['inventory'] if e['id'] in seen and e['status'] == 'retry_pending']
            retrying = bool(retries)
            eligible = retries or pending()
            if not eligible:
                if not move:
                    report.update(planned_count=sum(e['status']=='preview' for e in report['inventory']),
                        blocked_count=sum(e['status']=='preview' and not e.get('execution_ready') for e in report['inventory']))
                    return finish('preview')
                return finish('incomplete' if remaining() else 'completed')

            if move:
                frame, source = fresh if fresh is not None else fresh_capture()
                fresh = None
            else:
                source = Path(frame.meta['source_file'])

            # The stationary capture can finish while the planner is still working.
            wait_started = time.monotonic()
            candidate = lookahead_wait = None
            if not retrying and ahead is not None:
                candidate = held_candidate if held_candidate is not None else ahead.take()
                held_candidate = None
                lookahead_wait = time.monotonic()-wait_started
            observed_at = frame.meta.get('host_monotonic_s', wait_started)
            if move and observed_at is not None and time.monotonic()-observed_at >= MAX_OBSERVATION_AGE_S:
                frame, source = fresh_capture()
            selected = next((e for e in eligible if candidate is not None
                             and candidate.get('target_binding') == e['binding']), eligible[0])
            if candidate is not None and candidate.get('target_binding') != selected['binding']:
                record.setdefault('rejected_lookahead', []).append('different classified target/basket')
                candidate = None

            entry = selected; binding = entry['binding']; entry['attempts'] += 1
            if retrying:
                entry['post_drop_retries'] = entry.get('post_drop_retries', 0) + 1
                print(f"  ID {entry['id']}: 재시도 {entry['post_drop_retries']}/{MAX_POST_DROP_RETRIES}", flush=True)
            pick = out/'picks'/f"{sum(len(r['picks']) for r in report['rounds']):03}-id{entry['id']}-try{entry['attempts']}"
            pick.mkdir(parents=True)
            attempt = dict(target_id=entry['id'], binding=binding, status='planning', run=str(pick))
            if lookahead_wait is not None:
                attempt['lookahead_wait_s'] = lookahead_wait
            record['picks'].append(attempt); save()

            def start_next(_pipeline):
                if max_picks is not None and report['picked_count'] + 1 >= max_picks:
                    return dict(started=False, reason='max_picks_reached')
                next_entry = next((e for e in pending() if e['id'] != entry['id']), None)
                if next_entry is None:
                    return dict(started=False, reason='no_classified_remaining_target')
                next_binding = next_entry['binding']
                q = np.asarray(park['joints_rad']) + np.asarray(context.get('joint_offsets_rad', [0.]*6))
                return ahead.start(next_binding['scene'], [], scene_index=next_binding['scene_index'],
                    target_binding=next_binding, assets=str((root/'assets').resolve()),
                    robot=str(profile['robot'].resolve()), q=q.tolist(), transform=context['T_graspbase_tool'],
                    options=dict(fast=True, threshold=-1., stop_after='grasp', prompt='object',
                        max_width_m=context.get('aperture_m', .08), object_confidence=confidence,
                        use_runtime=use_runtime))

            try:
                result = pick_rgbd(root, pick, setup_path=profile['setup'], handeye_path=profile['handeye_file'],
                    robot=profile['robot'], mobile_config=profile['mobile_config'], snapshot=Path(source),
                    reviewed_target=binding, drop_bin=binding['drop_bin'],
                    drop_pose_file=out/f"drop-{binding['drop_bin']}.json", park_pose_file=out/'park.json',
                    return_to_park=True, stop_after='grasp', move=move, fast=True, max_age=MAX_OBSERVATION_AGE_S,
                    object_confidence=confidence, use_runtime=use_runtime,
                    _allow_partial_reviewed_target=move,
                    **(dict(_on_plan_ready=start_next) if ahead is not None and not retrying else {}),
                    **(dict(_prepared_candidate=candidate) if candidate is not None else {}))
            except ReviewedTargetChanged as exc:
                attempt.update(status='identity_changed', error=str(exc))
                if retrying:
                    entry.update(status='recheck_required', recheck_reason=str(exc))
                    save(); continue
                entry.pop('binding', None)
                memory.invalidate_identity(entry)
                entry['attempts'] -= 1  # identity was rejected before any grasp/planning execution
                identity_failures += 1; report['rescans'].append(dict(target_id=entry['id'], reason=str(exc)))
                if identity_failures >= 3: return finish('incomplete')
                if ahead is not None: ahead.close(cancel=True)
                if move:
                    rescan_snapshot = source
                needs_scan = True; save(); continue
            except ObjectPlanningError as exc:
                attempt.update(status='unreachable', error=str(exc))
                if retrying:
                    if entry['post_drop_retries'] >= MAX_POST_DROP_RETRIES:
                        entry['status'] = 'still_present'
                else:
                    entry['status'] = 'unreachable'
                save(); continue
            attempt.update(status=result['status'], lookahead=result.get('lookahead'),
                           lookahead_next=result.get('lookahead_next'))
            if not move:
                entry.update(status='preview', execution_ready=bool(result['execution_check']['ready']))
                save(); continue
            dropped, returned = result.get('drop') or {}, result.get('return') or {}
            if (result['status'] != 'completed' or dropped.get('gripper_opened') is not True
                    or dropped.get('target_reached') is not True or returned.get('target_reached') is not True
                    or returned.get('gripper_opened') is not True):
                raise ValueError('파지·투하·관측 자세 복귀가 확인되지 않았습니다.')
            fresh = fresh_capture()
            if any(frame.meta.get(key) != fresh[0].meta.get(key) for key in
                   ('camera_serial', 'handeye_sha256', 'world_frame', 'joint_offsets_rad')):
                raise ValueError('파지 전후 RGB-D의 장비·보정 정보가 달라졌습니다.')
            try:
                resolve_reviewed_target(binding, fresh[0], drop_bin=binding['drop_bin'], allow_partial=True)
            except ReviewedTargetChanged as exc:
                attempt['post_drop_check'] = dict(same_target_visible=False, detail=str(exc), snapshot=str(fresh[1]))
            else:
                attempt.update(status='target_remains',
                    post_drop_check=dict(same_target_visible=True, snapshot=str(fresh[1])))
                if entry.get('post_drop_retries', 0) < MAX_POST_DROP_RETRIES:
                    entry['status'] = 'retry_pending'
                    if ahead is not None and not retrying:
                        held_candidate = ahead.take(wait=False)
                        ahead.close(cancel=True)
                else:
                    entry['status'] = 'still_present'
                identity_failures = 0; save(); continue
            entry['status']='completed'; report['picked_count'] += 1; identity_failures = 0; save()
            if max_picks is not None and report['picked_count'] >= max_picks:
                return finish('limit_reached')
        return finish('incomplete')
    except BaseException as exc:
        failed = True
        report.update(status='interrupted' if isinstance(exc, KeyboardInterrupt) else 'failed', error=str(exc))
        atomic_json(out/'sort.json', report)
        raise
    finally:
        if ahead is not None: ahead.close(cancel=failed)
