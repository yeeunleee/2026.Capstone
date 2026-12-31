"""Navigation entry point for the copied grasp_pipeline pick pipeline (run through nav_grasp.bash).

  build-model  build the physical planning model for the attached arm inside the copy (no devices)
  pick         snapshot (from the control center's ROS camera stream) -> automatic object selection ->
               GraspGenX -> cuRobo plan in the depth ESDF + our Scout/basket CAD boxes -> execution checks
               -> optional execution (--move), optionally overriding unverified-calibration checks.

The grasp logic is yelee's pick_rgbd (upstream/grasp_pipeline/src/capstone_curobo/picking.py) with the small
navigation edits listed in source_refresh_20261125.json. This file only chooses inputs.
"""
import argparse, json, os, sys
from pathlib import Path

SKILL = Path(__file__).resolve().parent
CORE = SKILL / 'upstream/grasp_pipeline'
NAV = SKILL.parent
SETUP = CORE / 'calibration/physical_setup_cad_gap3mm_test.json'
HANDEYE = CORE / 'calibration/handeye_cad_gap3mm.json'
ROBOT = CORE / 'models/physical_nav/piper_physical.yml'
MOBILE = CORE / 'calibration/mobile_nav.toml'
CAD = NAV / 'arm_default/assembly/collision-model.json'
SKIP_BOXES = ('ground',)       # the planner already adds the physical floor plane from the setup


def cad_cuboids(path=CAD):
    """Scout body and basket boxes (PiPER base frame), inflated by their margins."""
    data = json.loads(Path(path).read_text())
    out = []
    for b in data['boxes']:
        if b['name'] in SKIP_BOXES: continue
        m = float(b.get('margin_m', 0.))
        out.append({'name': 'nav_' + b['name'], 'center': [float(x) for x in b['center']],
                    'dims': [float(d) + 2 * m for d in b['dims']]})
    return out


def main(argv=None):
    p = argparse.ArgumentParser()
    sub = p.add_subparsers(dest='command', required=True)
    sub.add_parser('build-model')
    sub.add_parser('bench').add_argument('run')
    sub.add_parser('serve')
    pk = sub.add_parser('pick')
    pk.add_argument('--snapshot', type=Path, required=True)
    pk.add_argument('--out', type=Path, required=True)
    pk.add_argument('--move', action='store_true')
    pk.add_argument('--override-checks', action='store_true')
    pk.add_argument('--stop-after', choices=['approach', 'grasp', 'lift'], default='grasp')
    pk.add_argument('--max-age', type=float, default=60.)
    pk.add_argument('--threshold', type=float, default=.7)
    pk.add_argument('--no-cad', action='store_true', help='depth ESDF only (diagnosis)')
    args = p.parse_args(argv)
    from capstone_curobo import app
    if Path(app.__file__).resolve().parent != CORE / 'src/capstone_curobo':
        raise RuntimeError('Wrong capstone_curobo import: refusing to use another checkout')
    if args.command == 'serve':
        import rgbd_grasp_worker
        rgbd_grasp_worker.main()
        return 0
    if args.command == 'bench':
        import bench_plan; bench_plan.main(args.run); return 0
    if args.command == 'build-model':
        return app.main(['build-physical', '--setup', str(SETUP), '--handeye-file', str(HANDEYE), '--out', str(ROBOT.parent)])
    app.prepare_runtime()
    result = run_pick(args.snapshot, args.out, move=args.move, override_checks=args.override_checks, stop_after=args.stop_after,
                      max_age=args.max_age, threshold=args.threshold, no_cad=args.no_cad)
    print(json.dumps({k: result.get(k) for k in ('status', 'completed_stages', 'failed_stage', 'error')}, ensure_ascii=False))
    return 0


def run_pick(snapshot, out, *, move=False, override_checks=False, stop_after='grasp', max_age=60., threshold=.7, no_cad=False):
    """One pick_rgbd call with the navigation inputs (also used by the warm server, rgbd_grasp_worker.py)."""
    out = Path(out); out.mkdir(parents=True, exist_ok=False)
    cuboids = [] if no_cad else cad_cuboids()
    (out / 'nav-inputs.json').write_text(json.dumps({'snapshot': str(snapshot), 'robot': str(ROBOT), 'setup': str(SETUP),
        'handeye': str(HANDEYE), 'mobile_config': str(MOBILE), 'cad_cuboids': cuboids, 'move': move,
        'override_checks': override_checks, 'stop_after': stop_after}, indent=1))
    from capstone_curobo.picking import pick_rgbd
    return pick_rgbd(CORE, out, setup_path=SETUP, handeye_path=HANDEYE, robot=ROBOT, mobile_config=MOBILE,
                     snapshot=Path(snapshot), threshold=threshold, move=move, stop_after=stop_after,
                     max_age=max_age, cuboids=cuboids, override_checks=override_checks)


if __name__ == '__main__':
    try:
        sys.exit(main())
    except Exception as exc:
        print(f'{type(exc).__name__}: {exc}', file=sys.stderr); sys.exit(2)
