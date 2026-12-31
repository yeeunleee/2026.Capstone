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
from .frames import DepthFrame, import_snapshot, select_object, synthetic_frame, synthetic_views, surface_in_mask, cluster_objects, fused_object_component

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
    os.environ.setdefault('GRASPGENX_CPP_RUNTIME_ARTIFACTS', str(ROOT/'assets/native/thor-sm110'))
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
    parser = argparse.ArgumentParser(description='PiPER RGB-D grasp planning; --move explicitly requests validated execution')
    commands = parser.add_subparsers(dest='command', required=True)
    d = commands.add_parser('doctor')
    d.add_argument('--gpu', action='store_true')
    commands.add_parser('fetch-assets')
    physical = commands.add_parser('build-physical', help='Apply TCP, floor, opening and wrist hardware; no devices')
    physical.add_argument('--setup', type=Path, default=ROOT/'calibration/physical_setup.json')
    physical.add_argument('--handeye-file', type=Path)
    physical.add_argument('--out', type=Path)
    execute = commands.add_parser('execute-plan', help='Validate a physical trajectory; --move explicitly enables hardware')
    execute.add_argument('plan', type=Path)
    execute.add_argument('--robot', type=Path, default=ROOT/'models/physical/piper_physical.yml')
    execute.add_argument('--move', action='store_true')
    execute.add_argument('--stop-after', choices=['approach', 'grasp', 'lift'], default='approach')
    execute.add_argument('--out', type=Path)
    execute.add_argument('--max-age', type=float, default=30., help='Max seconds between capture and motion (default 30)')
    execute.add_argument('--mobile-config', type=Path, help='Device profile for this arm/gripper test')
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
    pick_rgbd = commands.add_parser('pick-rgbd', help='Capture RGB-D -> grasp plan -> checks; --move requests execution',
        description='Capture RGB-D, detect objects and plan a grasp automatically. No object coordinates needed. '
                    'Default: preview only. '
                    '--move requests motion through all existing calibration and collision checks.')
    pick_rgbd.add_argument('--box', type=int, nargs=4, metavar=('X0', 'Y0', 'X1', 'Y1'),
                           help='Optional manual override in native depth pixels; default: automatic object detection')
    pick_rgbd.add_argument('--seed', type=int, nargs=2, help='Object pixel inside the box; default: box center')
    pick_rgbd.add_argument('--support-z', type=float, help='Optional support height override [m]; default: estimate from depth')
    pick_rgbd.add_argument('--snapshot', type=Path, help='Use an existing raw/snapshot.npz instead of opening the camera')
    pick_rgbd.add_argument('--setup', type=Path, default=ROOT/'calibration/physical_setup_cad_gap3mm_test.json')
    pick_rgbd.add_argument('--handeye-file', type=Path, default=ROOT/'calibration/handeye_cad_gap3mm.json')
    pick_rgbd.add_argument('--robot', type=Path, default=ROOT/'models/physical_cad_gap3mm_test/piper_physical.yml')
    pick_rgbd.add_argument('--mobile-config', type=Path, default=ROOT/'calibration/mobile_cad_gap3mm_test.toml')
    pick_rgbd.add_argument('--fast', action='store_true', help='Require the built native GraspGenX runtime')
    pick_rgbd.add_argument('--threshold', type=float, default=.7)
    pick_rgbd.add_argument('--move', action='store_true', help='Enable real motion only after all checks pass')
    pick_rgbd.add_argument('--stop-after', choices=['approach', 'grasp', 'lift'], default='grasp',
                           help='approach: move above object; grasp: descend and close; lift: also raise (default: grasp)')
    pick_rgbd.add_argument('--max-age', type=float, default=30., help='Maximum capture age at execution [s], default 30')
    pick_rgbd.add_argument('--out', type=Path, help='Fresh run folder; default: automatically named under runs/')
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
    pick.add_argument('--map', type=Path, help='Extract selected points from this fused Mapper surface')
    pick.add_argument('--out', type=Path)
    cluster = commands.add_parser('cluster', help='Separate 3D components above a known horizontal support plane')
    cluster.add_argument('frame', type=Path)
    cluster.add_argument('--support-z', type=float, required=True)
    cluster.add_argument('--out', type=Path)
    grasp = commands.add_parser('grasp', help='Run GraspGenX on selected object point cloud')
    grasp.add_argument('object', type=Path)
    grasp.add_argument('--fast', action='store_true')
    grasp.add_argument('--threshold', type=float, default=.7)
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
    pipeline.add_argument('--threshold', type=float, default=.7)
    pipeline.add_argument('--out', type=Path)
    args = parser.parse_args(argv)
    out = None
    try:
        if args.command == 'doctor':
            print(json.dumps(doctor(args.gpu), indent=2)); return 0
        if args.command == 'fetch-assets':
            from .assets import download_assets
            print(json.dumps(download_assets(ROOT/'assets'), indent=2)); return 0
        if args.command == 'build-physical':
            from .physical import build_physical
            print(build_physical(ROOT, setup_path=args.setup, handeye_path=args.handeye_file, out=args.out)); return 0
        if args.command == 'execute-plan':
            from .execution import dispatch
            print(json.dumps(dispatch(ROOT, args.plan, args.robot, move=args.move,
                stop_after=args.stop_after, out=args.out, max_age=args.max_age,
                finger_gap_mm=args.finger_gap_mm, mobile_config=args.mobile_config), indent=2)); return 0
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
            prepare_runtime()
            from .picking import pick_rgbd as run_pick
            result = run_pick(ROOT, out, box=args.box, seed=args.seed, support_z=args.support_z,
                              setup_path=args.setup, handeye_path=args.handeye_file, robot=args.robot,
                              mobile_config=args.mobile_config, snapshot=args.snapshot, fast=args.fast,
                              threshold=args.threshold, move=args.move, stop_after=args.stop_after,
                              max_age=args.max_age)
            print(json.dumps(result, indent=2))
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
                raw, mask = select_object(frames[0], (50, 35, 110, 85), seed=(80, 60))
                points = fused_object_component(mapper.surface(), raw, frames[0].meta['support_z_m']) if args.multiview else surface_in_mask(mapper.surface(), frames[0], mask)
                np.savez_compressed(out/'object.npz', points=points, mask=mask, meta=json.dumps(frames[0].meta))
        elif args.command == 'select':
            import cv2
            frame = DepthFrame.load(args.frame)
            points, mask = select_object(frame, tuple(args.box), tuple(args.seed) if args.seed else None, support_z=args.support_z)
            if args.map:
                with np.load(args.map, allow_pickle=False) as data:
                    if str(data['world_frame']) != frame.meta['world_frame']:
                        raise ValueError('Map and frame coordinate systems differ')
                    points = fused_object_component(data['surface_points'], points, args.support_z) if args.support_z is not None else surface_in_mask(data['surface_points'], frame, mask)
                if len(points) < 100:
                    raise ValueError('Fewer than 100 fused object surface points')
            np.savez_compressed(out/'object.npz', points=points, mask=mask, meta=json.dumps(frame.meta))
            gray = np.clip(frame.depth_m/1.5*255, 0, 255).astype(np.uint8)
            rgb = cv2.cvtColor(gray, cv2.COLOR_GRAY2BGR)
            rgb[mask] = [60, 220, 60]
            cv2.imwrite(str(out/'selected_depth.png'), rgb)
            print(f'{len(points)} object points: {out}/object.npz')
        elif args.command == 'cluster':
            frame = DepthFrame.load(args.frame)
            objects = cluster_objects(frame, args.support_z)
            for index, (points, mask) in enumerate(objects):
                np.savez_compressed(out/f'object_{index:03}.npz', points=points, mask=mask,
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
                record = planner.preview_grasps(np.asarray(args.q), [f'joint{i}' for i in range(1, 7)], poses[:20], transform, scores[:20])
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
                graspbase_to_tool=transform, fast=args.fast, threshold=args.threshold)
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
