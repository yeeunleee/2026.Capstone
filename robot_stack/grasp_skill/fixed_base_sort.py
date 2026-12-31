"""Stationary Scout: RealSense -> SAM3 -> Frontier classification -> PiPER pick/drop/park.

No ROS, Nav2, control-center, base CAN or velocity command is used. Preview is
the default. Uses the original grasp_pipeline profile and taught basket poses.
"""
import argparse
import base64
import json
from pathlib import Path
import shutil
import subprocess
import sys
import tempfile
import time
from datetime import datetime, timezone

from collection_worker import CORE
sys.path.insert(0, str(Path(__file__).resolve().parents[1] / 'brain'))
from classification_policy import CLASSIFICATION_POLICY

SIDES = {'trash': 'left', 'lost_property': 'right', 'unknown': None}
DEFAULT_CLASSIFIER_MODEL = 'claude-opus-5-5'
DEFAULT_MEMORY_DIR = Path(__file__).resolve().parents[1] / 'object_memory'


def classify_scene(scene, targets, *, intent, model=None, timeout=120):
    """Images in, schema-validated decisions out. The LLM has no execution tools."""
    if not shutil.which('claude'):
        raise ValueError('claude CLI가 없습니다. claude auth login 후 다시 실행하세요.')
    ids = [t['target_id'] for t in targets]
    schema = dict(type='object', additionalProperties=False, required=['objects'], properties=dict(
        objects=dict(type='array', minItems=len(ids), maxItems=len(ids), items=dict(
            type='object', additionalProperties=False, required=['target_id','category','reason'], properties=dict(
                target_id=dict(type='integer', enum=ids), category=dict(type='string', enum=list(SIDES)),
                reason=dict(type='string', minLength=1, maxLength=1000))))))
    content = [dict(type='text', text=(
        'Classify every numbered target using general knowledge, visible condition and the user instruction. '
        + CLASSIFICATION_POLICY +
        'Return one decision per target_id, with a concise Korean reason. Counts mentioned by the user do not limit which numbered targets to classify. '
        + 'User instruction: ' + intent))]
    def picture(path):
        return dict(type='image', source=dict(type='base64', media_type='image/jpeg',
                    data=base64.b64encode(Path(path).read_bytes()).decode()))
    content += [dict(type='text',text='Full scene; numbered outlines identify targets.'), picture(scene)]
    for target in targets:
        content += [dict(type='text',text=f"target_id={target['target_id']} crop"), picture(target['crop'])]
    message = dict(type='user', message=dict(role='user',content=content), parent_tool_use_id=None, session_id='')
    command = ['claude','-p','--input-format','stream-json','--output-format','stream-json','--verbose',
               '--json-schema',json.dumps(schema),'--tools','', '--strict-mcp-config',
               '--mcp-config','{"mcpServers":{}}','--disable-slash-commands','--no-session-persistence',
               '--settings','{"disableAllHooks":true}', '--setting-sources','user',
               '--system-prompt','You are the visual semantic classifier of a stationary mobile manipulator. Return only the requested structured decisions.']
    command += ['--model', model or DEFAULT_CLASSIFIER_MODEL]
    # Empty cwd: do not inherit the navigation/robot CLAUDE.md action policy.
    with tempfile.TemporaryDirectory(prefix='sort-classifier-') as directory:
        result = subprocess.run(command, input=json.dumps(message)+'\n', text=True,
                                capture_output=True, cwd=directory, timeout=timeout)
    if result.returncode:
        raise ValueError('Frontier 분류 호출 실패: '+(result.stderr.strip() or result.stdout.strip())[-1200:])
    events = [json.loads(line) for line in result.stdout.splitlines() if line.strip()]
    envelope = next((event for event in reversed(events) if event.get('type') == 'result'), None)
    if envelope is None:
        raise ValueError('Frontier 분류 종료 응답을 받지 못했습니다.')
    if envelope.get('is_error'):
        raise ValueError('Frontier 분류 응답 오류: '+str(envelope.get('result'))[:600])
    structured = envelope.get('structured_output')
    if structured is None:
        structured = json.loads(envelope.get('result',''))
    rows = structured['objects']
    if (len(rows) != len(ids) or {r.get('target_id') for r in rows} != set(ids)
            or any(type(r.get('target_id')) is not int or r.get('category') not in SIDES
                   or not isinstance(r.get('reason'),str) or not r['reason'].strip() for r in rows)):
        raise ValueError('분류 결과의 물체 ID·범주·개수가 관측과 일치하지 않습니다.')
    return {r['target_id']: dict(category=r['category'], reason=r['reason'], drop_bin=SIDES[r['category']]) for r in rows}


def capture_frame(root, folder, profile, *, snapshot=None):
    from capstone_curobo.capture import capture_snapshot
    from capstone_curobo.calibration import import_in_base, load_handeye
    from capstone_curobo.diagnostics import atomic_json
    from capstone_curobo.stationary import CaptureNotStationary
    folder.mkdir()
    if snapshot is None:
        attempts = []
        for attempt in range(3):
            capture = folder/('capture' if attempt == 0 else f'capture-retry-{attempt:02}')
            capture.mkdir()
            try:
                snapshot = capture_snapshot(root,capture,with_robot=True,mobile_config=profile['mobile_config'])
            except CaptureNotStationary as exc:
                attempts.append(dict(path=str(capture),status='not_stationary',error=str(exc)))
                atomic_json(folder/'capture-check.json',dict(status='failed' if attempt == 2 else 'waiting',attempts=attempts))
                if attempt == 2:
                    raise
                print(f'촬영 정지 확인 실패 ({attempt+1}/3). 0.5초 대기 후 새 RGB-D로 재확인합니다.',flush=True)
                time.sleep(.5)
            else:
                attempts.append(dict(path=str(capture),status='stationary',snapshot=str(snapshot)))
                atomic_json(folder/'capture-check.json',dict(status='stationary',attempts=attempts))
                break
    snapshot = Path(snapshot).resolve()
    h = load_handeye(profile['handeye_file'])
    frame = import_in_base(snapshot,profile['handeye_file'],
        Path(h.get('fk_urdf_path',root.parent/'rgbd_capture/models/piper_mdh.json')),
        json.loads(profile['setup'].read_text()))
    frame.save(folder/'frame.npz')
    return frame, snapshot


def observe(root, folder, profile, *, snapshot=None, confidence=.15, regions=(), use_runtime=True):
    import numpy as np
    from PIL import Image, ImageDraw
    from capstone_curobo.prompt_objects import detect_prompt_objects
    from capstone_curobo.robot_model import RobotGeometry
    from capstone_curobo.frozen_target import snapshot_digest
    from capstone_curobo.lookahead import save_scene
    frame, snapshot = capture_frame(root, folder, profile, snapshot=snapshot)
    excluded = RobotGeometry(str(profile['robot'])).observation_mask(frame)
    objects, _, details = detect_prompt_objects(frame,folder/'segmentation',prompt='object',
        confidence=confidence,excluded=excluded,exclusion_regions=regions,use_runtime=use_runtime)
    with np.load(snapshot,allow_pickle=False) as data: rgb=data['rgb'].copy()
    with np.load(folder/'segmentation/prompt-masks.npz',allow_pickle=False) as data: masks=data['rgb_masks'].copy()
    scene_path = save_scene(frame, objects, folder)
    image = Image.fromarray(rgb); scene=image.copy(); draw=ImageDraw.Draw(scene)
    targets=[]
    for index,obj in enumerate(objects):
        target=folder/f'target-{index:03}';target.mkdir()
        mask=masks[obj['source_index']]
        yy,xx=np.nonzero(mask)
        box=(int(xx.min()),int(yy.min()),int(xx.max())+1,int(yy.max())+1)
        draw.rectangle(box,outline=(255,110,0),width=3)
        draw.text((box[0]+3,box[1]+3),str(index),fill=(255,0,0),stroke_width=1,stroke_fill=(255,255,255))
        pad=max(12,int(max(box[2]-box[0],box[3]-box[1])*.2))
        crop=image.crop((max(0,box[0]-pad),max(0,box[1]-pad),min(image.width,box[2]+pad),min(image.height,box[3]+pad)))
        crop.thumbnail((640,640));crop.save(target/'target.jpg',quality=95)
        # Each pick receives this capture's exact selected RGB mask, not a new
        # automatic choice or a prompt that could match a different instance.
        np.savez_compressed(target/'target-mask.npz',rgb_mask=mask,snapshot_sha256=snapshot_digest(snapshot))
        targets.append(dict(target_id=index,centroid_m=obj['centroid_m'],crop=str(target/'target.jpg'),
                            mask=str(target/'target-mask.npz'),snapshot=str(snapshot),
                            scene=str(scene_path.resolve()),scene_index=index))
    scene.thumbnail((1280,960));scene.save(folder/'scene.jpg',quality=95)
    meta=dict(snapshot=str(snapshot),targets=targets,diagnostics=details)
    (folder/'observation.json').write_text(json.dumps(meta,ensure_ascii=False,indent=2))
    return frame,targets


def match_inventory(inventory, targets):
    import numpy as np
    used=set()
    for target in targets:
        matches=[(float(np.linalg.norm(np.asarray(entry['centroid_m'])-target['centroid_m'])),i)
                 for i,entry in enumerate(inventory) if i not in used]
        distance,index=min(matches,default=(float('inf'),len(inventory)))
        if distance > .03:
            index=len(inventory)
            inventory.append(dict(id=index,status='pending',attempts=0))
        entry=inventory[index];entry.update(centroid_m=target['centroid_m'],last_observed=time.monotonic())
        target['inventory_id']=index;used.add(index)
    return used


def run(root,out,*,setup_path,handeye_path,robot,mobile_config,move=False,snapshot=None,
        max_picks=None,confidence=.15,intent='장면의 물체를 일반 지식과 보이는 상태로 쓰레기·분실물로 구분해 수거해 주세요.',
        model=None,classifier_timeout=120,use_runtime=True,classifier=classify_scene,lookahead=True,
        memory_dir=DEFAULT_MEMORY_DIR):
    """Classify the complete scene before using the original lookahead pipeline."""
    import tomllib
    from capstone_curobo.physical import model_context,digest
    from capstone_curobo.dropping import prepare_drop_target
    from capstone_curobo.returning import prepare_park_target
    from capstone_curobo.diagnostics import atomic_json
    from classified_batch import run_batch
    if snapshot is not None and move: raise ValueError('--move는 새 촬영만 사용합니다.')
    profile=dict(setup=Path(setup_path),handeye_file=Path(handeye_path),robot=Path(robot),mobile_config=Path(mobile_config))
    pinned={str(p):digest(p) for p in (*profile.values(),root/'config/robot_profiles.json')}
    context=model_context(profile['robot'])
    if context is None: raise ValueError('현재 프로필의 물리 모델이 필요합니다.')
    config=tomllib.loads(profile['mobile_config'].read_text())
    for side in ('left','right'):
        target=prepare_drop_target(root,side,context,config)
        atomic_json(out/f'drop-{side}.json',target['pose'])
    park=prepare_park_target(root,config,context)
    atomic_json(out/'park.json',park)
    memory_dir = Path(memory_dir).resolve()
    report=dict(status='running',motion_requested=move,base_motion_requested=False,picked_count=0,
                rounds=[],inventory=[],output_dir=str(out),memory_dir=str(memory_dir),
                classifier='claude CLI (tools disabled)')
    return run_batch(root,out,profile,context,park,report,pinned,move=move,snapshot=snapshot,
        max_picks=max_picks,confidence=confidence,intent=intent,model=model,
        classifier_timeout=classifier_timeout,use_runtime=use_runtime,lookahead=lookahead,
        observer=observe,capture=capture_frame,classifier=classifier,match_inventory=match_inventory,
        memory_dir=memory_dir)


def arguments(argv=None):
    from capstone_curobo.gpu_clock import clock_ratio
    from capstone_curobo.motion_settings import validate_speed_scale,default_pick_speed_scale
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--move',action=argparse.BooleanOptionalAction,default=False,help='실제 파지·투하·복귀. 기본은 계획만')
    p.add_argument('--snapshot',type=Path,help='저장 촬영으로 분류·계획만 시험')
    p.add_argument('--max-picks',type=int,help='독립 시험의 수거 개수 제한. 생략하면 파지 가능한 모든 후보를 처리합니다.')
    p.add_argument('--object-confidence',type=float,default=.15)
    p.add_argument('--intent',default='장면의 물체를 일반 지식과 보이는 상태로 쓰레기·분실물로 구분해 수거해 주세요.')
    p.add_argument('--model', help=f'Claude 분류 모델 (기본값 {DEFAULT_CLASSIFIER_MODEL})')
    p.add_argument('--classifier-timeout',type=float,default=120.)
    p.add_argument('--runtime',action=argparse.BooleanOptionalAction,default=True)
    p.add_argument('--lookahead',action=argparse.BooleanOptionalAction,default=True,
                   help='현재 물체 파지·투하 중 다음 분류 대상의 경로를 병렬 계획 (기본 켜짐)')
    p.add_argument('--gpu-clock-ratio',type=clock_ratio,default=.5)
    p.add_argument('--speed-scale',type=validate_speed_scale,default=default_pick_speed_scale(),
                   help='원본 curobo-grasp pick-rgbd와 동일한 pick_speed_scale 기본값')
    p.add_argument('--out',type=Path)
    p.add_argument('--memory-dir', type=Path, default=DEFAULT_MEMORY_DIR,
                   help='물체 Crop과 분류·수거 기록을 누적할 디렉터리')
    args=p.parse_args(argv)
    if args.snapshot is not None and args.move:p.error('--snapshot은 --no-move에서만 사용합니다.')
    if (args.max_picks is not None and not 1<=args.max_picks<=100) or not 0<args.object_confidence<1 or not 1<=args.classifier_timeout<=180:
        p.error('max-picks: 1..100, object-confidence: (0,1), classifier-timeout: 1..180')
    return args


def main(argv=None):
    args = arguments(argv)
    from capstone_curobo.profiles import active_profile
    from capstone_curobo.app import prepare_runtime
    from capstone_curobo.gpu_clock import GpuClockLimit, drain_gpu_requests
    from capstone_curobo.motion_settings import speed_scale_environment
    from capstone_curobo.run_resources import run_scoped
    from capstone_curobo.runtime_client import settings
    profile=active_profile(CORE)
    out=(args.out or CORE/'runs'/('fixed-sort-'+datetime.now(timezone.utc).strftime('%Y%m%dT%H%M%S.%fZ'))).resolve()
    out.mkdir(parents=True,exist_ok=False)
    print('Run directory:',out,flush=True)
    print('Scout 이동 없음 · '+('실제 파지/투하 요청' if args.move else '분류·파지 계획만 (팔 구동 없음)'),flush=True)
    prepare_runtime()
    with speed_scale_environment(args.speed_scale), GpuClockLimit(args.gpu_clock_ratio,report_path=out/'gpu-clock.json',
            wait_idle=drain_gpu_requests,
            preserve_ceiling_hz=settings()['max_gpu_clock_hz'] if args.runtime else None):
        result=run_scoped(run)(CORE,out,setup_path=profile['setup'],handeye_path=profile['handeye_file'],
            robot=profile['robot'],mobile_config=profile['mobile_config'],move=args.move,snapshot=args.snapshot,
            max_picks=args.max_picks,confidence=args.object_confidence,intent=args.intent,model=args.model,
            classifier_timeout=args.classifier_timeout,use_runtime=args.runtime,lookahead=args.lookahead,
            memory_dir=args.memory_dir)
    summary_keys = ('status', 'picked_count', 'planned_count', 'blocked_count', 'error', 'output_dir', 'memory_dir')
    print(json.dumps({key: result.get(key) for key in summary_keys}, ensure_ascii=False, indent=2))
    return 0 if result['status'] in ('preview','completed','empty','limit_reached') else 2


if __name__=='__main__':raise SystemExit(main())
