"""Warm RGB-D grasp worker: the same pick_rgbd calls as nav_grasp.py, without the per-call GPU set-up.

Measured 2026-11-25 on the 11-24 replay: a fresh process spends ~45 s building and warming the cuRobo motion
planner (CUDA graphs / torch.compile) and ~10 s on the TSDF mapper, while the grasp IK for 14 candidates takes
0.6-0.9 s once warm. This process keeps, across requests:
  - the cuRobo motion planner (per robot model): each request swaps in its new scene (depth ESDF + CAD boxes +
    the physical floor) with update_world and resets the solver seeds, so results match a fresh planner;
  - the cuRobo Mapper (per mapper config): reset() before each scene;
  - the GraspGenX sampler and the robot observation-mask geometry.
The upstream modules are not edited: their constructors are wrapped here at import time.

Protocol (stdin/stdout, one JSON per line): {"cmd": "pick", "snapshot": ..., "out": ..., "move": .., ...}
-> "RESULT {json}". {"cmd": "warmup"} -> "RESULT {...}". EOF or {"cmd": "exit"} ends the process.
Run through nav_grasp.bash: bash nav_grasp.bash serve
"""
import json, sys, time, traceback
from pathlib import Path

WARMUP_MAP = Path(__file__).resolve().parent / 'warmup/map.npz'


def install_caches():
    import torch
    from capstone_curobo import planning, grasping, robot_model
    import curobo.perception as perception
    from curobo.scene import Scene, Cuboid

    planners = {}
    Base = planning.MotionPlanner

    class Shared:
        """What preview_pipeline gets from MotionPlanner(...): the cached planner with the new scene; close() keeps it."""
        def __init__(self, inner): self.__dict__['_inner'] = inner
        def __getattr__(self, name): return getattr(self._inner, name)
        def close(self): pass

    def motion_planner(robot_config, *, grid=None, cuboids=None, dynamics=False):
        key = (str(robot_config), bool(dynamics))
        inner = planners.get(key)
        if inner is None:
            inner = planners[key] = Base(robot_config, grid=grid, cuboids=cuboids, dynamics=dynamics)
        else:
            boxes = list(cuboids or [])
            if inner.physical:   # same floor plane the upstream constructor adds
                boxes.append(Cuboid(name='physical_floor', dims=[4., 4., 2.], pose=[0., 0., inner.physical['floor_z_m'] - 1., 1., 0., 0., 0.]))
            inner.scene = Scene(voxel=[] if grid is None else [grid], cuboid=boxes)
            inner.backend.update_world(inner.scene)
            inner.backend.reset_seed()
        return Shared(inner)
    planning.MotionPlanner = motion_planner

    mappers = {}
    MapperBase = perception.Mapper

    def mapper(config):
        key = (tuple(config.extent_meters_xyz), config.voxel_size, config.esdf_voxel_size,
               tuple(round(float(v), 6) for v in config.grid_center.detach().cpu().tolist()), config.image_height, config.image_width)
        m = mappers.get(key)
        if m is None: m = mappers[key] = MapperBase(config)
        else: m.reset()
        return m
    perception.Mapper = mapper

    generators = {}
    GenBase = grasping.GraspGenerator

    def generator(assets, *, fast=False, candidates=100):
        key = (str(Path(assets).resolve()), bool(fast), int(candidates))
        if key not in generators: generators[key] = GenBase(assets, fast=fast, candidates=candidates)
        return generators[key]
    grasping.GraspGenerator = generator

    geometries = {}
    GeoBase = robot_model.RobotGeometry

    def geometry(robot_config):
        if str(robot_config) not in geometries: geometries[str(robot_config)] = GeoBase(robot_config)
        return geometries[str(robot_config)]
    robot_model.RobotGeometry = geometry
    return dict(planners=planners, mappers=mappers, generators=generators, torch=torch)


def warmup():
    """Build the planner on a saved ESDF and load GraspGenX so the first real request is warm."""
    import nav_grasp
    from capstone_curobo import planning, grasping
    from capstone_curobo.planning import load_esdf
    from curobo.scene import Cuboid
    t = time.perf_counter()
    planner = WARMUP_MAP.exists()   # without the saved ESDF the planner is built on the first real request instead
    if planner:
        grid, _ = load_esdf(WARMUP_MAP)
        extra = [Cuboid(name=c['name'], dims=c['dims'], pose=[*c['center'], 1., 0., 0., 0.]) for c in nav_grasp.cad_cuboids()]
        planning.MotionPlanner(str(nav_grasp.ROBOT), grid=grid, cuboids=extra)
    grasping.GraspGenerator(nav_grasp.CORE / 'assets', fast=False)
    return {'warmup_s': round(time.perf_counter() - t, 1), 'planner_prebuilt': planner}


def main():
    import nav_grasp
    from capstone_curobo import app
    if Path(app.__file__).resolve().parent != nav_grasp.CORE / 'src/capstone_curobo':
        raise RuntimeError('Wrong capstone_curobo import: refusing to use another checkout')
    app.prepare_runtime()
    caches = install_caches()
    def reply(obj): sys.stdout.write('RESULT ' + json.dumps(obj, ensure_ascii=False, default=str) + '\n'); sys.stdout.flush()
    for line in sys.stdin:
        line = line.strip()
        if not line: continue
        t = time.perf_counter()
        try:
            req = json.loads(line); cmd = req.get('cmd')
            if cmd == 'exit': break
            if cmd == 'warmup': reply(dict(ok=True, **warmup())); continue
            if cmd != 'pick': raise ValueError(f'unknown cmd {cmd}')
            r = nav_grasp.run_pick(req['snapshot'], req['out'], move=bool(req.get('move')), override_checks=bool(req.get('override_checks')),
                                   stop_after=req.get('stop_after', 'grasp'), max_age=float(req.get('max_age', 60.)),
                                   threshold=float(req.get('threshold', .7)), no_cad=bool(req.get('no_cad')))
            reply(dict(ok=True, status=r.get('status'), elapsed_s=round(time.perf_counter() - t, 2)))
        except Exception as exc:
            traceback.print_exc(file=sys.stderr)
            reply(dict(ok=False, error=f'{type(exc).__name__}: {exc}', elapsed_s=round(time.perf_counter() - t, 2)))
        finally:
            try: caches['torch'].cuda.empty_cache()
            except Exception: pass


if __name__ == '__main__':
    main()
