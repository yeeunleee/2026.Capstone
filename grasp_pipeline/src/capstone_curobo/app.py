from __future__ import annotations
import argparse
import importlib.util
import json
import os
from pathlib import Path
import time
import traceback
from datetime import datetime, timezone
import numpy as np
from .frames import DepthFrame, import_snapshot, select_object, synthetic_frame, synthetic_views, cluster_objects
from .object_cloud import observed_object_cloud
from .gpu_clock import GpuClockLimit, clock_ratio
from .motion_settings import speed_scale_environment, validate_speed_scale, default_pick_speed_scale
from .sam3_runtime import DEFAULT_OBJECT_CONFIDENCE

ROOT = Path(__file__).resolve().parents[2]


def prepare_runtime() -> None:
    cache = ROOT/'.cache'
    cache.mkdir(exist_ok=True)
    os.environ.setdefault('XDG_CACHE_HOME', str(cache))
    os.environ.setdefault('WARP_CACHE_PATH', str(cache/'warp'))
    os.environ.setdefault('TRITON_CACHE_DIR', str(cache/'triton'))
    os.environ.setdefault('TORCHINDUCTOR_CACHE_DIR', str(cache/'torchinductor'))
    if Path('/usr/local/cuda/bin/ptxas').is_file():
        os.environ.setdefault('TRITON_PTXAS_PATH', '/usr/local/cuda/bin/ptxas')
    os.environ.setdefault('GRASPGENX_CPP_RUNTIME_LIBRARY', str(ROOT/'build/lib/libgraspgenx_runtime.so'))
    os.environ.setdefault('GRASPGENX_CPP_RUNTIME_ARTIFACTS', str(ROOT/'assets/native/thor-sm110-d200'))
    if importlib.util.find_spec('curobo'):
        import curobo.runtime as runtime
        runtime.cache_dir = str(cache/'curobo')


def output_dir(path: Path | None) -> Path:
    if path is None:
        path = ROOT/'runs'/datetime.now(timezone.utc).strftime('%Y%m%dT%H%M%S.%fZ')
    path.mkdir(parents=True, exist_ok=False)
    return path


def doctor(gpu: bool = False) -> dict:
    from .calibration import execution_readiness
    packages = {n: bool(importlib.util.find_spec(n)) for n in ('torch', 'warp', 'curobo', 'graspgenx', 'pyrealsense2')}
    report = {'packages': packages, 'hardware_opened': False,
              'assets_ready': (ROOT/'assets'/'manifest.json').is_file(),
              'execution': execution_readiness(ROOT)}
    if gpu and packages['torch']:
        import torch
        report['torch'] = torch.__version__
        report['cuda_available'] = torch.cuda.is_available()
        if report['cuda_available']:
            report['gpu'] = torch.cuda.get_device_name()
            report['compute_capability'] = list(torch.cuda.get_device_capability())
            x = torch.arange(100, device='cuda', dtype=torch.float32)
            report['gpu_sum'] = float((x*x).sum().item())
    return report


def main(argv=None) -> int:
    from .profiles import active_profile, select_profile
    profile = active_profile(ROOT)
    parser = argparse.ArgumentParser(description='PiPER RGB-D grasp planning and execution')
    commands = parser.add_subparsers(dest='command', required=True)
    selection = commands.add_parser('model-profile', help='Show/switch shared robot model defaults; no hardware')
    selection.add_argument('name', nargs='?', choices=['mdh', 'urdf-old'])
    d = commands.add_parser('doctor')
    d.add_argument('--gpu', action='store_true')
    commands.add_parser('fetch-assets')
    service = commands.add_parser('planner-service', help='Inspect/stop the reusable local planner; no robot control')
    service.add_argument('action', nargs='?', choices=['status', 'stop'], default='status')
    resident = commands.add_parser('runtime-service', help='Start/warm/inspect/stop resident GPU workers; no hardware')
    resident.add_argument('action', nargs='?', choices=['start', 'status', 'stop', 'restart'], default='status')
    resident.add_argument('--robot', type=Path, default=profile['robot'])
    resident.add_argument('--fast', action=argparse.BooleanOptionalAction, default=True)
    resident.add_argument('--sam3', action=argparse.BooleanOptionalAction, default=True)
    resident.add_argument('--gpu-clock-ratio', type=clock_ratio, default=.5)
    resident.add_argument('--speed-scale', type=validate_speed_scale, default=default_pick_speed_scale())
    physical = commands.add_parser('build-physical', help='Apply TCP, floor, opening and wrist hardware; no devices')
    physical.add_argument('--setup', type=Path, default=profile['setup'])
    physical.add_argument('--handeye-file', type=Path, default=profile['handeye_file'])
    physical.add_argument('--out', type=Path, default=profile['robot'].parent)
    execute = commands.add_parser('execute-plan', help='Validate a physical trajectory; --move explicitly enables hardware')
    execute.add_argument('plan', type=Path)
    execute.add_argument('--robot', type=Path, default=profile['robot'])
    execute.add_argument('--move', action='store_true')
    execute.add_argument('--speed-scale', type=validate_speed_scale,
                         help='Arm speed multiplier; default: shared config/motion.toml value (2)')
    execute.add_argument('--stop-after', choices=['approach', 'grasp', 'lift'], default='approach')
    execute.add_argument('--out', type=Path)
    execute.add_argument('--max-age', type=float, default=30., help='Max seconds between capture and motion (default 30)')
    execute.add_argument('--mobile-config', type=Path, default=profile['mobile_config'], help='Device profile for this arm/gripper test')
    execute.add_argument('--without-gripper', type=float, metavar='GAP_MM', dest='finger_gap_mm',
                         help='Approach only, no gripper feedback; give the measured finger gap in mm')
    demo = commands.add_parser('mapper-demo', help='Actual GPU Mapper on synthetic depth; no hardware')
    demo.add_argument('--out', type=Path)
    demo.add_argument('--multiview', action='store_true', help='Fuse five synthetic views of a 3D block')
    imp = commands.add_parser('import-snapshot', help='Convert existing RGB-D record to native-depth format')
    imp.add_argument('snapshot', type=Path)
    imp.add_argument('--out', required=True, type=Path)
    imp.add_argument('--inspect-handeye', action='store_true', help='Use the recorded joints and existing hand-eye; retain its verification status')
    imp.add_argument('--handeye-file', type=Path, help='Exact color-optical-to-flange calibration; implies --inspect-handeye')
    imp.add_argument('--setup', type=Path, help='Physical setup including joint offsets; required with --handeye-file')
    capture = commands.add_parser('capture', help='Record D435 using the existing hardware environment; never enable motors')
    capture.add_argument('--with-robot', action='store_true', help='Record stationary joint feedback too')
    capture.add_argument('--mobile-config', type=Path, help='Camera/CAN device profile for this arm')
    capture.add_argument('--out', type=Path)
    pick_rgbd = commands.add_parser('pick-rgbd', help='Capture RGB-D -> click selection -> native grasp plan -> execution',
        description='Capture RGB-D and select an object by clicking. Default: native GraspGenX inference, '
                    '120-second capture age, and real grasp execution after all existing checks pass. '
                    'Use --no-move for preview only.')
    selection_options = pick_rgbd.add_mutually_exclusive_group()
    selection_options.add_argument('--select', action=argparse.BooleanOptionalAction, default=None,
                                   help='Click RGB to create and confirm a SAM3 mask (default); --no-select uses automatic detection')
    selection_options.add_argument('--box', type=int, nargs=4, metavar=('X0', 'Y0', 'X1', 'Y1'),
                           help='Manual native-depth pixel box; bypasses the default click selection')
    selection_options.add_argument('--prompt', help='SAM3 text prompt for multiple objects, e.g. object; bypasses clicking')
    pick_rgbd.add_argument('--all', action='store_true', dest='pick_all',
                          help='Repeat fresh capture -> nearest feasible pick -> drop -> park; implies --prompt object')
    pick_rgbd.add_argument('--object-confidence', type=float, default=DEFAULT_OBJECT_CONFIDENCE,
                          help='SAM3 text detection confidence within (0, 1) (default: %(default)s)')
    pick_rgbd.add_argument('--max-picks', type=int, default=100, help='Maximum pick/drop cycles in --all mode (default 100)')
    pick_rgbd.add_argument('--max-object-attempts', type=int, default=2,
                          help='Maximum attempts for an object within 30 mm of a prior center (default 2)')
    pick_rgbd.add_argument('--park-pose-file', type=Path, help='Saved observation/park pose override for --all')
    pick_rgbd.add_argument('--seed', type=int, nargs=2, help='Object pixel inside the box; default: box center')
    pick_rgbd.add_argument('--support-z', type=float, help='Optional support height override [m]; default: estimate from depth')
    pick_rgbd.add_argument('--snapshot', type=Path, help='Use an existing raw/snapshot.npz instead of opening the camera')
    pick_rgbd.add_argument('--setup', type=Path, default=profile['setup'])
    pick_rgbd.add_argument('--handeye-file', type=Path, default=profile['handeye_file'])
    pick_rgbd.add_argument('--robot', type=Path, default=profile['robot'])
    pick_rgbd.add_argument('--mobile-config', type=Path, default=profile['mobile_config'])
    pick_rgbd.add_argument('--fast', action=argparse.BooleanOptionalAction, default=True,
                           help='Require native GraspGenX (default); --no-fast uses the regular inference backend')
    from .runtime_client import settings as runtime_settings
    pick_rgbd.add_argument('--runtime', action=argparse.BooleanOptionalAction,
                           default=runtime_settings()['enabled'],
                           help='Reuse resident GPU models (default); --no-runtime uses the one-shot pipeline')
    pick_rgbd.add_argument('--gpu-clock-ratio', type=clock_ratio, default=.5,
                           help='Thor system-wide GPU clock ceiling / current ceiling, (0, 1]; default: 0.5; 1 keeps the current ceiling')
    pick_rgbd.add_argument('--threshold', type=float, default=-1., help='Optional score cutoff; default -1 disables it')
    pick_rgbd.add_argument('--closing-noise-tolerant', action='store_true',
                          help='Legacy closing-sweep option; unused by the open-mesh gripper collision policy')
    pick_rgbd.add_argument('--move', action=argparse.BooleanOptionalAction, default=True,
                           help='Execute real motion after all checks pass (default); --no-move previews only')
    pick_rgbd.add_argument('--speed-scale', type=validate_speed_scale, default=default_pick_speed_scale(),
                           help='Arm speed multiplier, 0.25..4; default: motion.toml pick_speed_scale (4)')
    pick_rgbd.add_argument('--lookahead', action=argparse.BooleanOptionalAction, default=True,
                           help='In --all, prepare the next target during motion and revalidate before reuse')
    pick_rgbd.add_argument('--drop-bin', choices=['left', 'right'],
                           help='After grasping, reverse the grasp path and release above the saved basket pose')
    pick_rgbd.add_argument('--drop-pose-file', type=Path,
                           help='Optional saved drop pose override; requires --drop-bin')
    pick_rgbd.add_argument('--stop-after', choices=['approach', 'grasp', 'lift'], default='grasp',
                           help='approach: move above object; grasp: descend and close; lift: also raise (default: grasp)')
    pick_rgbd.add_argument('--max-age', type=float, default=120., help='Maximum capture age at execution [s], default 120')
    pick_rgbd.add_argument('--out', type=Path, help='Fresh run folder; default: automatically named under runs/')
    pick_rgbd.add_argument('--no-view', action='store_true', help='Save diagnostics without starting the 3D or SAM3 segmentation viewer')
    pick_rgbd.add_argument('--view-port', type=int, default=0, help='Viewer port; default: an available local port')
    review_run = commands.add_parser('review-run', help='Interactive 3D review of a saved/live run; never opens hardware')
    review_run.add_argument('run', type=Path)
    review_run.add_argument('--port', type=int, default=0)
    review_run.add_argument('--no-browser', action='store_true')
    review_run.add_argument('--robot', type=Path, help='Robot model override for legacy runs without a model snapshot')
    review_run.add_argument('--export', type=Path, help='Export a PNG of all top-k candidates instead of starting the viewer')
    review_run.add_argument('--object-index', type=int, default=0, help='Object index for --export (default: 0)')
    review_segmentation = commands.add_parser('review-segmentation', help='Show saved/live SAM3 RGB masks and scores; never opens hardware')
    review_segmentation.add_argument('run', type=Path)
    review_segmentation.add_argument('--port', type=int, default=0)
    review_segmentation.add_argument('--no-browser', action='store_true')
    sam3_live = commands.add_parser('sam3-live', help='Live RealSense RGB/depth and SAM3 prompt/threshold laboratory; no robot control')
    sam3_live.add_argument('--port', type=int, default=8097)
    sam3_live.add_argument('--serial', help='Override configured RealSense serial')
    sam3_live.add_argument('--mobile-config', type=Path, default=profile['mobile_config'])
    sam3_live.add_argument('--prompt', default='object')
    sam3_live.add_argument('--candidate-floor', type=float, default=.01)
    sam3_live.add_argument('--out', type=Path, help='New session directory')
    sam3_live.add_argument('--no-browser', action='store_true')
    sam3_live.add_argument('--token-file', type=Path, help='Reuse a private local session token across restarts')
    sam3_live.add_argument('--gpu-clock-ratio', type=clock_ratio, default=.5,
                           help='System-wide GPU clock ceiling ratio (default: 0.5); apply before SAM3 starts')
    map_cmd = commands.add_parser('map', help='Fuse recorded native-depth frames')
    map_cmd.add_argument('frames', type=Path, nargs='+')
    map_cmd.add_argument('--out', type=Path)
    map_cmd.add_argument('--robot', type=Path, help='Remove posed robot spheres using each frame q_capture')
    map_cmd.add_argument('--center', type=float, nargs=3)
    map_cmd.add_argument('--extent', type=float, nargs=3, default=[1.2, 1.2, 1.2])
    pick = commands.add_parser('select', help='Select an object in NATIVE DEPTH image pixels')
    pick.add_argument('frame', type=Path)
    pick.add_argument('--box', type=int, nargs=4, required=True, metavar=('X0','Y0','X1','Y1'))
    pick.add_argument('--seed', type=int, nargs=2)
    pick.add_argument('--support-z', type=float)
    pick.add_argument('--map', type=Path, help='Optional map coordinate-frame check; object points always come from depth')
    pick.add_argument('--out', type=Path)
    cluster = commands.add_parser('cluster', help='Separate 3D components above a known horizontal support plane')
    cluster.add_argument('frame', type=Path)
    cluster.add_argument('--support-z', type=float, required=True)
    cluster.add_argument('--out', type=Path)
    grasp = commands.add_parser('grasp', help='Run GraspGenX on selected object point cloud')
    grasp.add_argument('object', type=Path)
    grasp.add_argument('--fast', action='store_true')
    grasp.add_argument('--threshold', type=float, default=-1., help='Optional score cutoff; default -1 disables it')
    grasp.add_argument('--out', type=Path)
    model = commands.add_parser('build-piper', help='Build nominal CAD collision model for offline preview')
    model.add_argument('--out', type=Path, default=ROOT/'models')
    model.add_argument('--reuse-spheres', type=Path, help='Reuse fitted local-link spheres from the same CAD meshes')
    plan = commands.add_parser('plan-grasp', help='Offline path preview; no robot execution')
    plan.add_argument('grasps', type=Path)
    plan.add_argument('--map', type=Path, required=True)
    plan.add_argument('--robot', type=Path, required=True)
    plan.add_argument('--q', type=float, nargs=6, required=True)
    plan.add_argument('--graspbase-to-tool', type=Path, required=True, help='JSON 4x4 transform; never assume model-base equals real TCP')
    plan.add_argument('--out', type=Path)
    smoke = commands.add_parser('plan-demo', help='GPU path test between two FK-defined states; no hardware')
    smoke.add_argument('--robot', default='franka.yml')
    smoke.add_argument('--out', type=Path)
    review = commands.add_parser('review', help='Save scene/grasp and timed-joint plots without opening hardware')
    review.add_argument('--map', type=Path)
    review.add_argument('--grasps', type=Path)
    review.add_argument('--plan', type=Path)
    review.add_argument('--out', type=Path)
    pipeline = commands.add_parser('pipeline', help='Recorded depth -> Mapper -> GraspGenX -> optional offline motion preview')
    pipeline.add_argument('frame', type=Path)
    pipeline.add_argument('--box', type=int, nargs=4, help='Optional manual ROI; default: detect objects automatically')
    pipeline.add_argument('--seed', type=int, nargs=2)
    pipeline.add_argument('--support-z', type=float)
    pipeline.add_argument('--robot', type=Path)
    pipeline.add_argument('--q', type=float, nargs=6)
    pipeline.add_argument('--graspbase-to-tool', type=Path)
    pipeline.add_argument('--fast', action='store_true')
    pipeline.add_argument('--runtime', action='store_true', help='Use resident inference/mapping for recorded data')
    pipeline.add_argument('--threshold', type=float, default=-1., help='Optional score cutoff; default -1 disables it')
    pipeline.add_argument('--out', type=Path)
    args = parser.parse_args(argv)
    if args.command == 'pick-rgbd' and args.select is None:
        args.select = args.box is None and args.prompt is None and not args.pick_all
    if args.command == 'pick-rgbd':
        if args.pick_all:
            if not 1 <= args.max_picks <= 1000 or not 1 <= args.max_object_attempts <= 10:
                parser.error('--max-picks must be within [1, 1000]; --max-object-attempts within [1, 10]')
            if args.select or args.box is not None or args.seed is not None:
                parser.error('--all requires text selection; do not combine with --select, --box or --seed')
            if args.drop_bin is None or args.stop_after != 'grasp':
                parser.error('--all requires --drop-bin left/right and --stop-after grasp')
            if args.snapshot is not None and args.move:
                parser.error('--all --move requires fresh captures; use --no-move with --snapshot')
            if args.prompt is None:
                args.prompt = 'object'
        elif args.park_pose_file is not None:
            parser.error('--park-pose-file requires --all')
        if args.prompt is not None and (not args.prompt.strip() or not 0 < args.object_confidence < 1):
            parser.error('--prompt must not be empty; --object-confidence must be within (0, 1)')
    out = None
    try:
        if args.command == 'sam3-live':
            from .sam3_live import main as live_main
            options = ['--port', str(args.port), '--mobile-config', str(args.mobile_config),
                       '--prompt', args.prompt, '--candidate-floor', str(args.candidate_floor),
                       '--gpu-clock-ratio', str(args.gpu_clock_ratio)]
            if args.serial:
                options.extend(['--serial', args.serial])
            if args.out:
                options.extend(['--out', str(args.out)])
            if args.no_browser:
                options.append('--no-browser')
            if args.token_file:
                options.extend(['--token-file', str(args.token_file)])
            return live_main(options)
        if args.command == 'model-profile':
            result = select_profile(args.name, ROOT) if args.name else profile
            print(json.dumps(result, indent=2, default=str)); return 0
        if args.command == 'review-run':
            if args.export:
                from .review import render_candidate_sheet
                folder = args.run/'pipeline' if (args.run/'pipeline').is_dir() else args.run
                print(render_candidate_sheet(args.export, folder/'candidates'/f'{args.object_index:03}'))
                return 0
            from .viewer import serve
            serve(args.run, port=args.port, open_browser=not args.no_browser, robot=args.robot)
            return 0
        if args.command == 'review-segmentation':
            from .prompt_viewer import serve
            serve(args.run, port=args.port, open_browser=not args.no_browser)
            return 0
        if args.command == 'doctor':
            print(json.dumps(doctor(args.gpu), indent=2)); return 0
        if args.command == 'planner-service':
            from .planner_service import status, stop
            print(json.dumps(stop() if args.action == 'stop' else status(), indent=2)); return 0
        if args.command == 'runtime-service':
            from .runtime_service import runtime_status, start_runtime, stop_runtime
            if args.action == 'status':
                result = runtime_status()
            elif args.action == 'stop':
                result = stop_runtime()
            else:
                with speed_scale_environment(args.speed_scale), GpuClockLimit(args.gpu_clock_ratio,
                        report_path=ROOT/'.cache/runtime/startup-gpu-clock.json',
                        preserve_ceiling_hz=runtime_settings()['max_gpu_clock_hz']):
                    if args.action == 'restart':
                        stop_runtime()
                    result = start_runtime(args.robot, fast=args.fast, sam3=args.sam3)
            print(json.dumps(result, indent=2)); return 0
        if args.command == 'fetch-assets':
            from .assets import download_assets
            print(json.dumps(download_assets(ROOT/'assets'), indent=2)); return 0
        if args.command == 'build-physical':
            from .physical import build_physical
            print(build_physical(ROOT, setup_path=args.setup, handeye_path=args.handeye_file, out=args.out)); return 0
        if args.command == 'execute-plan':
            from .execution import dispatch
            with speed_scale_environment(args.speed_scale):
                print(json.dumps(dispatch(ROOT, args.plan, args.robot, move=args.move,
                    stop_after=args.stop_after, out=args.out, max_age=args.max_age,
                    finger_gap_mm=args.finger_gap_mm, mobile_config=args.mobile_config), indent=2))
            return 0
        if args.command == 'import-snapshot':
            if args.out.exists():
                raise ValueError('Output already exists')
            if args.inspect_handeye or args.handeye_file:
                from .calibration import import_in_base
                old = ROOT.parent/'rgbd_capture'
                if args.handeye_file and args.setup is None:
                    raise ValueError('--handeye-file requires --setup to avoid reusing another arm\'s joint offsets')
                setup = json.loads((args.setup or ROOT/'calibration/physical_setup.json').read_text())
                frame = import_in_base(args.snapshot, args.handeye_file or old/'calibration'/'handeye.json', old/'models'/'piper_mdh.json', setup)
            else:
                frame = import_snapshot(args.snapshot)
            frame.save(args.out)
            print(f'{args.out}: {frame.meta["world_frame"]}; verified={frame.meta["calibration_verified"]}')
            return 0
        if args.command == 'build-piper':
            prepare_runtime()
            from .robot_model import build_piper
            print(build_piper(ROOT.parent/'rgbd_capture'/'models'/'piper_visual', args.out, args.reuse_spheres))
            return 0
        out = output_dir(args.out)
        if args.command == 'capture':
            from .capture import capture_snapshot
            capture_snapshot(ROOT, out, with_robot=args.with_robot, mobile_config=args.mobile_config)
            print(f'Captured: {out}/frame.npz; ROI image: {out}/depth.png; native depth, camera frame')
        elif args.command == 'pick-rgbd':
            print(f'Run directory: {out.resolve()}', flush=True)
            with speed_scale_environment(args.speed_scale), GpuClockLimit(args.gpu_clock_ratio, report_path=out/'gpu-clock.json',
                    preserve_ceiling_hz=runtime_settings()['max_gpu_clock_hz'] if args.runtime else None):
                if not args.no_view:
                    from .diagnostics import start_viewer
                    try:
                        viewer = start_viewer(out, port=args.view_port, robot=args.robot)
                        print(f'3D viewer starting (PID {viewer["pid"]}); URL: {out}/viewer.json; log: {viewer["log"]}', flush=True)
                    except OSError as exc:
                        print(f'3D viewer could not start: {exc}; diagnostics will still be saved', flush=True)
                    if args.prompt is not None:
                        from .diagnostics import start_prompt_viewer
                        try:
                            prompt_viewer = start_prompt_viewer(out)
                            print(f'SAM3 viewer starting (PID {prompt_viewer["pid"]}); URL: {out}/prompt-viewer.json', flush=True)
                        except OSError as exc:
                            print(f'SAM3 viewer could not start: {exc}; segmentation images will still be saved', flush=True)
                prepare_runtime()
                from .picking import pick_rgbd as run_pick
                result = run_pick(ROOT, out, box=args.box, seed=args.seed, support_z=args.support_z,
                                  setup_path=args.setup, handeye_path=args.handeye_file, robot=args.robot,
                                  mobile_config=args.mobile_config, snapshot=args.snapshot, fast=args.fast,
                                  threshold=args.threshold, move=args.move, stop_after=args.stop_after,
                                  max_age=args.max_age, interactive=args.select,
                                  closing_noise_tolerant=args.closing_noise_tolerant,
                                  drop_bin=args.drop_bin, drop_pose_file=args.drop_pose_file,
                                  prompt=args.prompt, object_confidence=args.object_confidence,
                                  pick_all=args.pick_all, max_picks=args.max_picks,
                                  max_object_attempts=args.max_object_attempts, park_pose_file=args.park_pose_file,
                                  use_runtime=args.runtime, lookahead=args.lookahead)
            print(json.dumps(result, indent=2))
            if result.get('status') == 'incomplete':
                print(result.get('message') or f"연속 파지 미완료: {result.get('reason', 'unknown')}", flush=True)
                return 2
        elif args.command in ('map', 'mapper-demo'):
            prepare_runtime()
            from .mapping import SceneMapper
            frames = (synthetic_views() if args.multiview else [synthetic_frame()]) if args.command == 'mapper-demo' else [DepthFrame.load(p) for p in args.frames]
            options = {}
            geometry = None
            if args.command == 'map':
                if len(frames) > 1 and frames[0].meta['world_frame'] == 'color_optical':
                    raise ValueError('Multiple captures require a shared base frame; import with hand-eye first')
                options['extent'] = args.extent
                if args.center is not None:
                    options['center'] = args.center
                elif frames[0].meta['world_frame'] == 'color_optical':
                    options['center'] = (0., 0., .6)
                if args.robot:
                    from .robot_model import RobotGeometry
                    geometry = RobotGeometry(str(args.robot.resolve()))
            mapper = SceneMapper(frames[0], **options)
            for frame in frames:
                mapper.integrate(frame, excluded=geometry.observation_mask(frame) if geometry else None)
            if args.command == 'mapper-demo':
                frames[0].save(out/'frame.npz')
                for index, frame in enumerate(frames):
                    frame.save(out/f'view_{index:02}.npz')
            print(json.dumps(mapper.save(out), indent=2))
            if args.command == 'mapper-demo':
                _, mask = select_object(frames[0], (50, 35, 110, 85), seed=(80, 60))
                cloud = observed_object_cloud(frames[0], mask)
                np.savez_compressed(out/'object.npz', points=cloud.points, mask=mask, cleaned_mask=cloud.mask,
                                    point_cloud=json.dumps(cloud.report), meta=json.dumps(frames[0].meta))
        elif args.command == 'select':
            import cv2
            frame = DepthFrame.load(args.frame)
            _, mask = select_object(frame, tuple(args.box), tuple(args.seed) if args.seed else None, support_z=args.support_z)
            if args.map:
                with np.load(args.map, allow_pickle=False) as data:
                    if str(data['world_frame']) != frame.meta['world_frame']:
                        raise ValueError('Map and frame coordinate systems differ')
            cloud = observed_object_cloud(frame, mask)
            points = cloud.points
            np.savez_compressed(out/'object.npz', points=points, mask=mask, cleaned_mask=cloud.mask,
                                point_cloud=json.dumps(cloud.report), meta=json.dumps(frame.meta))
            gray = np.clip(frame.depth_m/1.5*255, 0, 255).astype(np.uint8)
            rgb = cv2.cvtColor(gray, cv2.COLOR_GRAY2BGR)
            rgb[mask] = [60, 220, 60]
            cv2.imwrite(str(out/'selected_depth.png'), rgb)
            print(f'{len(points)} object points: {out}/object.npz')
        elif args.command == 'cluster':
            frame = DepthFrame.load(args.frame)
            objects = cluster_objects(frame, args.support_z)
            for index, (points, mask) in enumerate(objects):
                cloud = observed_object_cloud(frame, mask)
                points = cloud.points
                np.savez_compressed(out/f'object_{index:03}.npz', points=points, mask=mask,
                                    cleaned_mask=cloud.mask, point_cloud=json.dumps(cloud.report),
                                    meta=json.dumps(dict(frame.meta, object_id=index)))
            print(f'{len(objects)} unclassified objects: {out}')
        elif args.command == 'grasp':
            prepare_runtime()
            from .grasping import GraspGenerator
            with np.load(args.object, allow_pickle=False) as data:
                points, meta = data['points'], json.loads(str(data['meta']))
            started = time.perf_counter()
            generator = GraspGenerator(ROOT/'assets', fast=args.fast)
            load_s = time.perf_counter()-started
            started = time.perf_counter()
            poses, scores = generator.generate(points, threshold=args.threshold)
            inference_s = time.perf_counter()-started
            np.savez_compressed(out/'grasps.npz', poses=poses, scores=scores, points=points,
                meta=json.dumps(dict(meta, pose_frame='graspgenx_gripper_base', execution_authorized=False)))
            (out/'grasp.json').write_text(json.dumps({'backend': 'GraspGenX', 'native_fast': args.fast,
                'load_s': load_s, 'first_inference_s': inference_s, 'candidates': len(poses),
                'score_range': [float(scores.min()), float(scores.max())]}, indent=2))
            print(f'{len(poses)} GraspGenX candidates: {out}/grasps.npz')
        elif args.command == 'plan-grasp':
            prepare_runtime()
            from .planning import MotionPlanner, load_esdf
            grid, world = load_esdf(args.map)
            with np.load(args.grasps, allow_pickle=False) as data:
                poses, scores, meta = data['poses'], data['scores'], json.loads(str(data['meta']))
            if world != meta['world_frame'] or world not in ('base_link', 'base_link_inspection', 'synthetic_base'):
                raise ValueError('Grasps and map must share a robot-base frame, not camera coordinates')
            transform = np.asarray(json.loads(args.graspbase_to_tool.read_text()))
            planner = MotionPlanner(str(args.robot.resolve()), grid=grid, dynamics=False)
            try:
                record = planner.preview_grasps(np.asarray(args.q), [f'joint{i}' for i in range(1, 7)], poses, transform, scores)
                record['observation'] = meta
                (out/'plan.json').write_text(json.dumps(record, indent=2, allow_nan=False))
                print(f'Offline preview: {out}/plan.json')
            finally:
                planner.close()
        elif args.command == 'review':
            from .review import render_review
            render_review(out, map_path=args.map, grasps_path=args.grasps, plan_path=args.plan)
            print(f'Review figures: {out}')
        elif args.command == 'pipeline':
            prepare_runtime()
            from .pipeline import preview_pipeline
            transform = None if args.graspbase_to_tool is None else np.asarray(json.loads(args.graspbase_to_tool.read_text()))
            result = preview_pipeline(DepthFrame.load(args.frame), out, ROOT/'assets',
                box=args.box, seed=args.seed, support_z=args.support_z,
                robot=args.robot.resolve() if args.robot else None, q=args.q,
                graspbase_to_tool=transform, fast=args.fast, threshold=args.threshold, use_runtime=args.runtime)
            print(json.dumps(result, indent=2))
        elif args.command == 'plan-demo':
            prepare_runtime()
            from .planning import MotionPlanner
            planner = MotionPlanner(args.robot)
            try:
                b = planner.backend
                state = b.default_joint_state.clone()
                q = state.position.detach().cpu().numpy().reshape(-1)
                state.position[..., 0] += .15
                goal = b.compute_kinematics(state).tool_poses.get_link_pose(b.tool_frames[0])
                matrix = goal.get_matrix().detach().cpu().numpy().reshape(4, 4)
                record = planner.plan_pose(q, b.joint_names, matrix)
                (out/'plan.json').write_text(json.dumps(record, indent=2, allow_nan=False))
                print(f'GPU planning succeeded: {out}/plan.json')
            finally:
                planner.close()
        return 0
    except Exception as exc:
        if out is not None:
            (out/'error.json').write_text(json.dumps({'error': f'{type(exc).__name__}: {exc}', 'traceback': traceback.format_exc()}, indent=2))
        parser.exit(1, f'{type(exc).__name__}: {exc}\n')


if __name__ == '__main__':
    raise SystemExit(main())
