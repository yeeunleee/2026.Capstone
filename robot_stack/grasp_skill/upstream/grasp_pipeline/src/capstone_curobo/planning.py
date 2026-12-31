"""Persistent cuRoboV2-Fast planner with explicit trajectory and frame contracts."""
from __future__ import annotations
import numpy as np
import hashlib
from pathlib import Path
from .frames import rigid_transform


class GraspPlanningError(ValueError):
    def __init__(self, message: str, diagnostics: dict):
        super().__init__(message)
        self.diagnostics = diagnostics


def summarize_ik(result) -> dict:
    """Report endpoint feasibility separately from path planning."""
    def array(value):
        if value is None:
            return None
        if hasattr(value, 'detach'):
            value = value.detach().cpu().numpy()
        return np.asarray(value)

    def minimum(value):
        values = array(value)
        if values is None or not values.size or not np.isfinite(values).all():
            return None
        return float(values.min())

    success = array(getattr(result, 'success', None))
    feasible = array(getattr(result, 'feasible', None))
    return dict(success=bool(success is not None and success.any()),
                constraints_feasible=None if feasible is None else bool(feasible.any()),
                min_position_error_m=minimum(getattr(result, 'position_error', None)),
                min_rotation_error=minimum(getattr(result, 'rotation_error', None)))


def approach_axis(T_graspbase_tool):
    """Map the GraspGenX +Z approach into the configured cuRobo tool axes."""
    direction = rigid_transform(T_graspbase_tool)[:3, :3].T @ np.array([0., 0., 1.])
    axis = int(np.argmax(np.abs(direction)))
    if not np.isclose(abs(direction[axis]), 1., atol=1e-5):
        raise ValueError('Configure a tool frame with an axis aligned to the GraspGenX approach direction')
    return 'xyz'[axis], float(np.sign(direction[axis]))


def trajectory_record(trajectory) -> dict:
    """Copy one already-trimmed successful result before another planner call."""
    if trajectory.dt is None or trajectory.joint_names is None:
        raise ValueError('Trajectory must carry timing and named joints')
    intervals = trajectory.dt.detach().cpu().numpy().reshape(-1)
    if not len(intervals) or not np.allclose(intervals, intervals[0]):
        raise ValueError('Expected one constant interpolation timestep')
    dt = float(intervals[0])
    if not np.isfinite(dt) or dt <= 0:
        raise ValueError('Invalid trajectory timestep')
    out = {'joint_names': list(trajectory.joint_names), 'dt_s': dt}
    for field in ('position', 'velocity', 'acceleration', 'jerk'):
        value = getattr(trajectory, field, None)
        if value is None:
            continue
        array = value.detach().cpu().numpy()
        while array.ndim > 2 and array.shape[0] == 1:
            array = array[0]
        if array.ndim != 2 or not np.isfinite(array).all() or array.shape[1] != len(out['joint_names']):
            raise ValueError(f'Expected one finite trajectory for {field}')
        out[field] = array.tolist()
    if len(out.get('position', [])) < 2:
        raise ValueError('Trajectory contains fewer than two valid samples')
    if any(len(out[field]) != len(out['position']) for field in ('velocity', 'acceleration', 'jerk') if field in out):
        raise ValueError('Trajectory derivative horizons differ')
    out['time_s'] = (np.arange(len(out['position'])) * dt).tolist()
    return out


EXECUTION_MAX_VELOCITY = .1   # rad/s; execute-plan rejects > 0.12 rad/s
START_LIMIT_MARGIN = .03      # rad; cuRobo rejects starts pinned to a limit


def retime(phases: dict, max_velocity: float = EXECUTION_MAX_VELOCITY) -> float:
    """Slow all phases by one factor so no joint exceeds max_velocity.

    Positions (the collision-checked path) are unchanged; only time stretches:
    dt*s, velocity/s, acceleration/s^2, jerk/s^3. Returns the factor s >= 1.
    """
    peak = max(float(np.max(np.abs(np.diff(np.asarray(p['position']), axis=0)))) / p['dt_s']
               for p in phases.values())
    s = max(1., peak / max_velocity)
    for p in phases.values():
        p['dt_s'] *= s
        p['time_s'] = (np.arange(len(p['position'])) * p['dt_s']).tolist()
        for field, power in (('velocity', 1), ('acceleration', 2), ('jerk', 3)):
            if field in p:
                p[field] = (np.asarray(p[field]) / s**power).tolist()
    return s


def urdf_joint_limits(robot_config: str, joint_names: list[str]) -> np.ndarray:
    import yaml
    import xml.etree.ElementTree as ET
    kin = yaml.safe_load(Path(robot_config).read_text())['robot_cfg']['kinematics']
    joints = {j.get('name'): j for j in ET.parse(kin['urdf_path']).getroot().findall('joint')}
    return np.array([[float(joints[n].find('limit').get(k)) for k in ('lower', 'upper')] for n in joint_names])


def check_start_margin(q, limits, margin: float = START_LIMIT_MARGIN) -> None:
    q = np.asarray(q, dtype=float)
    for i, (value, (lo, hi)) in enumerate(zip(q, limits), 1):
        if value < lo + margin or value > hi - margin:
            raise ValueError(f'Start joint{i}={value:.3f} rad is within {margin} rad of its limit '
                             f'[{lo:.3f}, {hi:.3f}]; move the arm away from the limit and capture again')


class MotionPlanner:
    def __init__(self, robot_config: str, *, grid=None, cuboids=None, dynamics=False):
        from curobo.motion_planner import MotionPlanner as Backend, MotionPlannerCfg
        from curobo.scene import Scene, Cuboid
        from .physical import model_context
        path = Path(robot_config)
        self.physical = model_context(path) if path.is_file() else None
        cuboids = list(cuboids or [])
        if self.physical:
            cuboids.append(Cuboid(name='physical_floor', dims=[4., 4., 2.],
                pose=[0., 0., self.physical['floor_z_m']-1., 1., 0., 0., 0.]))
        self.scene = Scene(voxel=[] if grid is None else [grid], cuboid=cuboids)
        cfg = MotionPlannerCfg.create(robot=robot_config, scene_model=self.scene,
            collision_cache={'cuboid': 16, 'mesh': 4}, graph_planner_algorithm='rrt',
            enable_trajopt=True, enable_timeopt=True, enable_inverse_dynamics=dynamics,
            use_cuda_graph=True, max_goalset=20)
        self.backend = Backend(cfg)
        self.robot_config = robot_config
        path = Path(robot_config)
        self.model_sha256 = hashlib.sha256(path.read_bytes()).hexdigest() if path.is_file() else None
        self.dynamics = dynamics
        self.backend.warmup(enable_graph=True, num_warmup_iterations=2)

    def plan_pose(self, q: np.ndarray, joint_names: list[str], T_world_tool: np.ndarray) -> dict:
        import torch
        from curobo.types import JointState, Pose, GoalToolPose
        b = self.backend
        if len(b.tool_frames) != 1:
            raise ValueError('This adapter requires one explicitly configured tool frame')
        start = JointState.from_position(torch.as_tensor(q, dtype=torch.float32, device='cuda').reshape(1, -1), joint_names=joint_names)
        start = start.reorder(b.joint_names)
        pose = Pose.from_matrix(torch.as_tensor(rigid_transform(T_world_tool), device='cuda'))
        goal = GoalToolPose.from_poses({b.tool_frames[0]: pose})
        result = b.plan_pose(goal, start, max_attempts=3)
        if result is None or result.success is None or not bool(result.success.all()):
            raise ValueError('cuRobo rejected the requested motion')
        record = trajectory_record(result.get_interpolated_plan())
        record.update(backend='curoboV2-Fast', trajectory_source=result.trajectory_source,
                      inverse_dynamics=self.dynamics, execution_authorized=False, model_sha256=self.model_sha256,
                      physical_model=self.physical)
        return record

    def close(self) -> None:
        self.backend.destroy()

    def preview_grasps(self, q: np.ndarray, joint_names: list[str], poses: np.ndarray,
                       T_graspbase_tool: np.ndarray, scores: np.ndarray | None = None) -> dict:
        """Offline grasp preview with all collision links enabled.

        Candidates are planned one at a time in score order. A multi-goal call
        to this pinned cuRobo fails after goal selection (non-contiguous pose
        slice inside plan_grasp); single-goal calls avoid that code path.
        """
        import torch
        from scipy.spatial.transform import Rotation
        from curobo.types import JointState, GoalToolPose
        if poses.ndim != 3 or poses.shape[1:] != (4, 4) or not 1 <= len(poses) <= 20:
            raise ValueError('Supply 1..20 grasp poses')
        transform = rigid_transform(T_graspbase_tool)
        if self.physical and not np.allclose(transform, self.physical['T_graspbase_tool'], atol=1e-8):
            raise ValueError('Physical model requires its generated graspbase_to_tcp.json transform')
        axis, sign = approach_axis(transform)
        goals = np.stack([rigid_transform(p) @ transform for p in poses])
        rotations = Rotation.from_matrix(goals[:, :3, :3]).as_quat()[:, [3, 0, 1, 2]]
        b = self.backend
        if len(b.tool_frames) != 1:
            raise ValueError('Exactly one configured tool frame is required')
        if Path(self.robot_config).is_file():
            check_start_margin(q, urdf_joint_limits(self.robot_config, joint_names))
        start = JointState.from_position(torch.as_tensor(q, dtype=torch.float32, device='cuda').reshape(1, -1), joint_names=joint_names).reorder(b.joint_names)
        order = np.argsort(-np.asarray(scores)) if scores is not None else np.arange(len(goals))
        statuses = []
        diagnostics = dict(stage='inverse_kinematics', motion_commands_sent=False, candidates=[])
        for index in order:
            target = GoalToolPose(tool_frames=b.tool_frames,
                position=torch.tensor(goals[index, :3, 3], dtype=torch.float32, device='cuda').reshape(1, 1, 1, 1, 3),
                quaternion=torch.tensor(rotations[index], dtype=torch.float32, device='cuda').reshape(1, 1, 1, 1, 4))
            # A full goalset TrajOpt call repeats unsuccessful IK up to twenty
            # times and returns None, hiding the actual endpoint failure.
            ik = summarize_ik(b.ik_solver.solve_pose(target, current_state=start, return_seeds=1))
            candidate = dict(index=int(index), goal_position_m=goals[index, :3, 3].tolist(), ik=ik)
            diagnostics['candidates'].append(candidate)
            if not ik['success']:
                candidate['failed_stage'] = 'inverse_kinematics'
                continue
            result = b.plan_grasp(target, start, grasp_approach_axis=axis, grasp_approach_offset=-.08*sign,
                grasp_lift_in_tool_frame=False, grasp_lift_offset=.08,
                disable_collision_links=[], use_trajopt_for_goalset_selection=True,
                grasp_path_tolerance=(.005, .05), lift_path_tolerance=(.005, .05))
            if result.success is not None and bool(result.success.all()):
                break
            candidate.update(failed_stage='path', status=result.status)
            statuses.append(f'{int(index)}: {result.status}')
        else:
            valid_ik = sum(c['ik']['success'] for c in diagnostics['candidates'])
            if not valid_ik:
                errors = [c['ik']['min_position_error_m'] for c in diagnostics['candidates']
                          if c['ik']['min_position_error_m'] is not None]
                residual = f'; best returned position residual {min(errors)*1000:.1f} mm' if errors else ''
                raise GraspPlanningError(
                    f'No valid grasp IK for any of {len(goals)} candidates{residual}. '
                    'Check object position/orientation, joint limits and collisions; try placing the object closer.', diagnostics)
            diagnostics['stage'] = 'path'
            raise GraspPlanningError('No collision-free grasp preview: ' + '; '.join(statuses), diagnostics)
        phases = {}
        for phase in ('approach', 'grasp', 'lift'):
            trajectory = getattr(result, f'get_{phase}_interpolated_plan')()
            if trajectory is None:
                raise ValueError(f'Missing {phase} trajectory')
            phases[phase] = trajectory_record(trajectory)
        time_scale = retime(phases)
        return {'backend': 'curoboV2-Fast', 'preview_only': True, 'execution_authorized': False,
                'model_sha256': self.model_sha256,
                'physical_model': self.physical,
                'goalset_index': int(index), 'candidates_tried': len(diagnostics['candidates']),
                'time_scale': time_scale, 'execution_max_velocity_rad_s': EXECUTION_MAX_VELOCITY,
                'phases': phases, 'inverse_dynamics': self.dynamics,
                'T_graspbase_tool': transform.tolist(), 'approach_axis': axis, 'approach_sign': sign,
                'contact_links_disabled': [], 'held_object_collision_checked': False,
                'reason': 'Preview: no object attachment or measured TCP; all robot links keep collision checks'}


def load_esdf(path):
    import torch
    from curobo.scene import VoxelGrid
    with np.load(path, allow_pickle=False) as data:
        grid = VoxelGrid(name='observed_scene', pose=data['grid_pose'].tolist(),
            dims=data['grid_dims'].tolist(), voxel_size=float(data['voxel_m']),
            feature_tensor=torch.as_tensor(data['esdf'], device='cuda'),
            feature_dtype=torch.float16 if data['esdf'].dtype == np.float16 else torch.float32)
        return grid, str(data['world_frame'])
