"""Persistent cuRoboV2-Fast planner with explicit trajectory and frame contracts."""
from __future__ import annotations
import numpy as np
import hashlib
import copy
from pathlib import Path
from .frames import rigid_transform
from .motion_settings import load_motion_settings
from .firmware_timing import retime_to_firmware, check_firmware_timing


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


EXECUTION_MAX_VELOCITY = .4   # Shared/manual default; pick_speed_scale has its own default.
START_LIMIT_MARGIN = .03      # rad; cuRobo rejects starts pinned to a limit
GRASP_PHASES = ('approach', 'grasp', 'lift')
# [2026-12-09 불꽃-2] grasp plans keep this far inside the measured firmware joint limits (0.5 deg)
JOINT_LIMIT_MARGIN_RAD = 0.0087
APPROACH_DISTANCES_M = (.08, .06, .04)


def retime(phases: dict, max_velocity: float | None = None) -> float:
    """Slow all phases by one factor so no joint exceeds max_velocity.

    Positions (the collision-checked path) are unchanged; only time stretches:
    dt*s, velocity/s, acceleration/s^2, jerk/s^3. Returns the factor s >= 1.
    """
    if max_velocity is None:
        max_velocity = load_motion_settings().max_velocity_rad_s
    if not np.isfinite(max_velocity) or max_velocity <= 0:
        raise ValueError('Maximum execution velocity must be positive and finite')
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
        self.cuboids = cuboids
        cfg = MotionPlannerCfg.create(robot=robot_config, scene_model=self.scene,
            collision_cache={'cuboid': 16, 'mesh': 4}, graph_planner_algorithm='rrt',
            enable_trajopt=True, enable_timeopt=True, enable_inverse_dynamics=dynamics,
            use_cuda_graph=True, max_goalset=20)
        self.backend = Backend(cfg)
        self.robot_config = robot_config
        path = Path(robot_config)
        self.model_sha256 = hashlib.sha256(path.read_bytes()).hexdigest() if path.is_file() else None
        self.dynamics = dynamics
        self.motion_settings = load_motion_settings()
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
        self._trajectory_checker = None
        self.backend.destroy()

    def validate_saved_plan(self, plan):
        """Check cached path segments against current world, self and joint bounds."""
        import torch
        from curobo.collision_checking import RobotCollisionChecker, RobotCollisionCheckerCfg
        if plan.get('model_sha256') != self.model_sha256 or plan.get('physical_model') != self.physical:
            raise ValueError('Cached trajectory physical model is stale')
        settings = load_motion_settings()
        if plan.get('motion_settings') != settings.record():
            raise ValueError('Cached trajectory motion settings changed')
        limits = (plan.get('firmware_timing') or {}).get('limits')
        if limits is not None:
            check_firmware_timing(plan['phases'], limits)
        checker = getattr(self, '_trajectory_checker', None)
        if checker is None:
            cfg = RobotCollisionCheckerCfg.load_from_config(robot_config=self.robot_config,
                scene_collision_checker=self.backend.scene_collision_checker,
                collision_activation_distance=.005)
            checker = self._trajectory_checker = RobotCollisionChecker(cfg)
        if checker.collision_constraint is None:
            raise ValueError('Cached trajectory validation requires current scene collisions')
        stop = plan.get('planned_stop_after')
        if stop not in GRASP_PHASES or list(plan['phases']) != list(GRASP_PHASES[:GRASP_PHASES.index(stop)+1]):
            raise ValueError('Cached trajectory phases are invalid')
        counts, previous = {}, None
        with torch.inference_mode():
            for name, phase in plan['phases'].items():
                positions = np.asarray(phase['position'], np.float32)
                names, dt = phase['joint_names'], phase['dt_s']
                if (positions.ndim != 2 or positions.shape != (len(positions), len(names))
                        or len(positions) < 2 or not np.isfinite(positions).all()
                        or not np.isfinite(dt) or dt < .005
                        or not np.allclose(phase['time_s'], np.arange(len(positions))*dt, atol=1e-6)
                        or np.max(np.abs(np.diff(positions, axis=0)/dt)) > settings.max_velocity_rad_s+1e-6):
                    raise ValueError('Cached trajectory samples/timing are invalid')
                if previous is not None and np.max(np.abs(previous-positions[0])) > .003:
                    raise ValueError('Cached trajectory is discontinuous')
                previous = positions[-1]
                order = [names.index(joint) for joint in checker.kinematics.joint_names]
                dense = [positions[0]]
                for begin, end in zip(positions, positions[1:]):
                    subdivisions = max(1, int(np.ceil(np.max(np.abs(end-begin))/.005)))
                    dense.extend(begin+(end-begin)*(step/subdivisions) for step in range(1, subdivisions+1))
                samples = np.ascontiguousarray(np.asarray(dense, np.float32)[:, order])
                for begin in range(0, len(samples), 128):
                    batch = samples[begin:begin+128]
                    if len(batch) < 128:
                        batch = np.concatenate([batch, np.repeat(batch[-1:], 128-len(batch), axis=0)])
                    valid = checker.validate_trajectory(torch.as_tensor(batch, dtype=torch.float32,
                                                                         device='cuda').unsqueeze(0))
                    if not bool(valid.all()):
                        raise ValueError(f'Cached {name} path collides with the current scene or robot')
                counts[name] = len(samples)
        return dict(ok=True, checked_samples=counts, max_joint_step_rad=.005,
                    world_collision=True, self_collision=True, joint_bounds=True)

    def update_grid(self, grid) -> None:
        """Replace the target-specific voxel map, retaining the fixed floor."""
        from curobo.scene import Scene
        self.scene = Scene(voxel=[grid], cuboid=self.cuboids)
        self.backend.update_world(self.scene)

    def _plan_grasp_attempt(self, start, goal_matrix, grasp_q, axis, sign,
                            distance, stop_after, attempt):
        """Keep the final grasp's IK branch when choosing the approach state.

        An independently solved approach can reach a wrist branch that cannot
        continue to the grasp within the joint limits. Seed approach IK from the
        already valid grasp, then plan to that joint state explicitly. Every
        phase still uses cuRobo's unchanged scene and collision constraints.
        """
        import torch
        from scipy.spatial.transform import Rotation
        from curobo.types import JointState, GoalToolPose
        from .diagnostics import ik_details
        b = self.backend

        def joint(q):
            return JointState.from_position(torch.as_tensor(q, dtype=torch.float32,
                device='cuda').reshape(1, -1), joint_names=b.joint_names)

        def goal(matrix):
            quat = Rotation.from_matrix(matrix[:3, :3]).as_quat()[[3, 0, 1, 2]]
            return GoalToolPose(tool_frames=b.tool_frames,
                position=torch.tensor(matrix[:3, 3], dtype=torch.float32, device='cuda').reshape(1, 1, 1, 1, 3),
                quaternion=torch.tensor(quat, dtype=torch.float32, device='cuda').reshape(1, 1, 1, 1, 4))

        def succeeded(result):
            return result is not None and result.success is not None and bool(result.success.all())

        pregrasp = goal_matrix.copy()
        pregrasp[:3, 3] -= distance * sign * goal_matrix[:3, 'xyz'.index(axis)]
        attempt['approach_goal_pose'] = pregrasp.tolist()
        final_state = joint(grasp_q)
        pre_ik = b.ik_solver.solve_pose(goal(pregrasp), current_state=final_state,
            seed_config=final_state.position[:, None, :].repeat(1, b.ik_solver.config.num_seeds, 1),
            return_seeds=1)
        attempt['approach_ik'] = dict(summarize_ik(pre_ik), **ik_details(pre_ik, list(b.joint_names)))
        if not succeeded(pre_ik):
            attempt.update(failed_phase='approach_ik', status='Approach IK failed.')
            return None
        # Copy the selected endpoint: the IK solver reuses its result storage.
        pre_state = joint(pre_ik.solution.detach().cpu().numpy().reshape(-1))
        phases = attempt['partial_phases'] = {}
        for phase in GRASP_PHASES[:GRASP_PHASES.index(stop_after)+1]:
            if phase == 'approach':
                result = b.plan_cspace(pre_state, start, max_attempts=20)
            else:
                endpoint = goal_matrix.copy()
                if phase == 'lift':
                    endpoint[2, 3] += .08
                # Reconstruct the reached endpoint from the trimmed trajectory,
                # rather than a view of reusable solver output or padded samples.
                reached = joint(phases[GRASP_PHASES[GRASP_PHASES.index(phase)-1]]['position'][-1])
                result = b.plan_pose_waypoints(goal(endpoint), reached,
                    path_tolerance=(.005, .05), final_tolerance=(.005, .05),
                    max_attempts=20, outer_iterations=4, finetune_attempts=1,
                    track_orientation=True)
            attempt[f'{phase}_success'] = succeeded(result)
            if not attempt[f'{phase}_success']:
                attempt.update(failed_phase=phase, status=f'Planning {phase} failed.')
                return None
            phases[phase] = trajectory_record(result.get_interpolated_plan())
        attempt.update(status='success')
        return phases

    @staticmethod
    def _limit_margin_problem(phases, firmware_limits):
        """[2026-12-09 불꽃-2] First joint whose planned position comes within JOINT_LIMIT_MARGIN_RAD of a measured
        firmware limit, as text, or None. The arm tracks the plan with up to ~0.02 rad error, and the retreat ends at
        the approach end pose; a plan at the limit made the live pose check stop the arm while holding the object."""
        if firmware_limits is None:
            return None
        for name, phase in phases.items():
            q = np.asarray(phase['position'], dtype=float)
            for j, record in enumerate(firmware_limits):
                lo, hi = float(record['min_rad']), float(record['max_rad'])
                if q[:, j].min() < lo + JOINT_LIMIT_MARGIN_RAD or q[:, j].max() > hi - JOINT_LIMIT_MARGIN_RAD:
                    return (f'{name}: joint{j + 1} {np.degrees(q[:, j].min()):.1f}..{np.degrees(q[:, j].max()):.1f} deg '
                            f'within {np.degrees(JOINT_LIMIT_MARGIN_RAD):.1f} deg of limit '
                            f'{np.degrees(lo):.1f}..{np.degrees(hi):.1f}')
        return None

    def _record_grasp_plan(self, phases, index, transform, axis, sign, candidates_tried,
                           distance, stop_after, *, firmware_limits=None):
        settings = getattr(self, 'motion_settings', None) or load_motion_settings()
        # Preserve the old scale<=2 timing, then compress its timeline for the
        # new pick target, then fit each phase to measured firmware limits.
        speedup = max(1., settings.speed_scale/2.)
        time_scale = retime(phases, settings.max_velocity_rad_s/speedup)
        speedup = min(speedup, min(phase['dt_s']/.005 for phase in phases.values()))
        for phase in phases.values():
            phase['dt_s'] /= speedup
            phase['time_s'] = (np.arange(len(phase['position']))*phase['dt_s']).tolist()
            for field, power in (('velocity', 1), ('acceleration', 2), ('jerk', 3)):
                if field in phase:
                    phase[field] = (np.asarray(phase[field])*speedup**power).tolist()
        time_scale /= speedup
        timing = (retime_to_firmware(phases, firmware_limits, settings.max_velocity_rad_s)
                  if firmware_limits is not None else dict(available=False, reason='limits not in observation'))
        factors = {name: timing.get('phases', {}).get(name, {}).get('time_scale', 1.) for name in phases}
        return {'backend': 'curoboV2-Fast', 'preview_only': True, 'execution_authorized': False,
                'model_sha256': self.model_sha256, 'physical_model': self.physical,
                'goalset_index': int(index), 'candidates_tried': candidates_tried,
                'time_scale': time_scale, 'trajectory_speedup': speedup,
                'phase_time_scales': {name: time_scale*factor for name, factor in factors.items()},
                'phase_speedup': {name: speedup/factor for name, factor in factors.items()},
                'firmware_timing': timing,
                'execution_max_velocity_rad_s': settings.max_velocity_rad_s,
                'motion_settings': settings.record(),
                'phases': phases, 'inverse_dynamics': self.dynamics,
                'T_graspbase_tool': transform.tolist(), 'approach_axis': axis, 'approach_sign': sign,
                'approach_distance_m': distance, 'planned_stop_after': stop_after,
                'contact_links_disabled': [], 'held_object_collision_checked': False,
                'reason': 'Preview: all robot links keep collision checks; held-object lift is unchecked'}

    def preview_grasps(self, q: np.ndarray, joint_names: list[str], poses: np.ndarray,
                       T_graspbase_tool: np.ndarray, scores: np.ndarray | None = None,
                       *, diagnostics_path: Path | None = None, closing_check=None,
                       stop_after: str = 'lift', pose_check=None, gripper_check=None,
                       candidate_order=None, candidate_metadata=None, max_candidates=40, firmware_limits=None) -> dict:
        """Offline grasp preview with all collision links enabled.

        Candidates follow the supplied priority, or score order for legacy callers. Each valid final IK seeds its
        approach IK; only the requested phases are required for success.
        """
        import torch
        from scipy.spatial.transform import Rotation
        from curobo.types import JointState, GoalToolPose
        from .diagnostics import atomic_json, ik_details
        if stop_after not in GRASP_PHASES:
            raise ValueError('stop_after must be approach, grasp or lift')
        if closing_check is not None and gripper_check is not None:
            raise ValueError('Choose one gripper collision policy')
        if poses.ndim != 3 or poses.shape[1:] != (4, 4) or not 1 <= len(poses) <= 200:
            raise ValueError('Supply 1..200 grasp poses')
        if type(max_candidates) is not int or not 1 <= max_candidates <= 200:
            raise ValueError('max_candidates must be within 1..200')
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
        if candidate_order is None:
            order = np.argsort(-np.asarray(scores), kind='stable') if scores is not None else np.arange(len(goals))
        else:
            order = np.asarray(candidate_order)
            if order.ndim != 1 or (order.size and (not np.issubdtype(order.dtype, np.integer)
                    or order.min() < 0 or order.max() >= len(poses))) or len(np.unique(order)) != len(order):
                raise ValueError('candidate_order must contain unique valid pose indices')
            order = order.astype(int)
        order = order[:max_candidates]
        if candidate_metadata is not None and len(candidate_metadata) != len(poses):
            raise ValueError('Candidate metadata must match the pose count')
        statuses = []
        closing_fallback = None
        planning_attempts = 0
        diagnostics = dict(stage='inverse_kinematics', motion_commands_sent=False, candidates=[],
                           q_start_rad=np.asarray(q).tolist(), joint_names=list(joint_names),
                           model_sha256=self.model_sha256, robot=self.robot_config,
                           T_graspbase_tool=transform.tolist(),
                           requested_stop_after=stop_after, approach_distances_m=list(APPROACH_DISTANCES_M),
                           position_tolerance_m=.005, orientation_tolerance=.05)
        diagnostics.update(candidate_count=len(poses), max_planning_candidates=max_candidates,
                           planning_order=order.tolist(), planning_attempts=0)
        if candidate_metadata is not None:
            diagnostics['candidate_metadata'] = candidate_metadata
            for i, meta in enumerate(candidate_metadata):
                if meta.get('eligible') is False:
                    diagnostics['candidates'].append(dict(meta, index=i, status='gripper_failed', failed_stage='gripper_collision'))
                    statuses.append(f"{i}: {'; '.join((meta.get('gripper_pose_check') or {}).get('reasons', []))}")

        def publish():
            if diagnostics_path is not None:
                atomic_json(diagnostics_path, diagnostics)

        publish()
        for index in order:
            target = GoalToolPose(tool_frames=b.tool_frames,
                position=torch.tensor(goals[index, :3, 3], dtype=torch.float32, device='cuda').reshape(1, 1, 1, 1, 3),
                quaternion=torch.tensor(rotations[index], dtype=torch.float32, device='cuda').reshape(1, 1, 1, 1, 4))
            # A full goalset TrajOpt call repeats unsuccessful IK up to twenty
            # times and returns None, hiding the actual endpoint failure.
            candidate = dict(index=int(index), goal_position_m=goals[index, :3, 3].tolist(),
                             goal_pose=goals[index].tolist(), status='ik_running')
            if candidate_metadata is not None:
                candidate.update(candidate_metadata[int(index)])
                if candidate.get('eligible') is False:
                    raise ValueError('Planning order contains a prefiltered collision candidate')
            diagnostics['candidates'].append(candidate)
            publish()
            if pose_check is not None:
                checked = pose_check(int(index))
                candidate['gripper_pose_check'] = checked
                if checked['ok'] is not True:
                    candidate.update(status='gripper_failed', failed_stage='gripper_collision')
                    statuses.append(f"{int(index)}: {'; '.join(checked['reasons'])}")
                    publish()
                    continue
            planning_attempts += 1
            diagnostics['planning_attempts'] = planning_attempts
            ik_result = b.ik_solver.solve_pose(target, current_state=start, return_seeds=1)
            ik = summarize_ik(ik_result)
            ik.update(ik_details(ik_result, list(b.joint_names)))
            candidate['ik'] = ik
            if not ik['success']:
                candidate.update(failed_stage='inverse_kinematics', status='ik_failed')
                publish()
                continue
            candidate['status'] = 'path_running'
            diagnostics['stage'] = 'path'
            publish()
            grasp_q = ik.get('returned_q_rad')
            if grasp_q is None:
                raise ValueError('Successful IK did not return a named joint solution')
            candidate['attempts'] = []
            phases = None
            for distance in APPROACH_DISTANCES_M:
                attempt = dict(approach_distance_m=distance, status='running')
                candidate['attempts'].append(attempt)
                publish()
                phases = self._plan_grasp_attempt(start, goals[index], grasp_q, axis, sign,
                                                  distance, stop_after, attempt)
                publish()
                if phases is not None:
                    break
            # [2026-12-09 불꽃-2] 관절 한계 여유 (사용자: "응 줄여줘"). 04:04 j5 69.8/70 deg, 05:06 j4 -99.8/-100 deg:
            # 들어 올린 뒤 측정 각도가 한계를 넘어 실행이 멈춤. 한계 0.5도 안쪽을 쓰는 후보는 버리고 다음 후보로 (기록된 계획 96개: 한계 실패 5건은 여유 0.17-0.23도, 성공 계획은 0.19-0.29도 6개 외엔 0.63도 이상).
            # 이전 파일: robot_stack/backups/limit-margin-20261209/orig/planning.py
            if phases is not None:
                problem = self._limit_margin_problem(phases, firmware_limits)
                if problem is not None:
                    candidate.update(status='limit_margin_failed', failed_stage='joint_limit_margin', limit_margin=problem)
                    statuses.append(f'{int(index)}: {problem}')
                    publish()
                    continue
            if phases is not None:
                # Diagnostics retain the original collision-checked timing.
                plan = self._record_grasp_plan(copy.deepcopy(phases), index, transform, axis, sign,
                                               planning_attempts, distance, stop_after, firmware_limits=firmware_limits)
                if gripper_check is not None:
                    checked = gripper_check(plan)
                    plan['gripper_collision_policy'] = checked['policy']
                    plan['gripper_collision_check'] = checked
                    plan['gripper_collision_checked'] = checked['ok'] is True
                    plan['closing_sweep_collision_checked'] = False
                    candidate['gripper_collision_check'] = checked
                    if checked['ok'] is not True:
                        candidate.update(status='gripper_failed', failed_stage='gripper_collision')
                        if closing_fallback is None:
                            closing_fallback = plan
                        diagnostics['stage'] = 'gripper_collision'
                        publish()
                        continue
                if closing_check is not None and stop_after != 'approach':
                    closing = closing_check(plan)
                    plan['closing_sweep'] = closing
                    plan['closing_sweep_collision_checked'] = closing['ok'] is True
                    candidate['closing_sweep'] = closing
                    if closing['ok'] is not True:
                        candidate.update(status='closing_failed', failed_stage='closing_sweep')
                        if closing_fallback is None:
                            closing_fallback = plan
                        diagnostics['stage'] = 'closing_sweep'
                        publish()
                        continue
                candidate['status'] = 'selected'
                diagnostics.update(stage='complete', selected_index=int(index))
                publish()
                return plan
            candidate.update(failed_stage='path', status='path_failed', path_status=attempt['status'])
            for phase in GRASP_PHASES:
                if f'{phase}_success' in attempt:
                    candidate[f'{phase}_success'] = attempt[f'{phase}_success']
            if attempt.get('partial_phases'):
                candidate['partial_phases'] = attempt['partial_phases']
            publish()
            statuses.append(f"{int(index)}: {attempt['status']}")
        else:
            if closing_fallback is not None:
                # Preserve the arm preview without authorizing a failed gripper check.
                diagnostics.update(stage='gripper_collision' if gripper_check is not None else 'closing_sweep',
                                   preview_index=closing_fallback['goalset_index'])
                closing_fallback['candidates_tried'] = planning_attempts
                publish()
                return closing_fallback
            if not any('ik' in c for c in diagnostics['candidates']):
                diagnostics['stage'] = 'gripper_collision'
                publish()
                raise GraspPlanningError('No open-gripper collision-free candidate: '+'; '.join(statuses), diagnostics)
            valid_ik = sum(c.get('ik', {}).get('success', False) for c in diagnostics['candidates'])
            if not valid_ik:
                diagnostics['stage'] = 'inverse_kinematics'
                publish()
                errors = [c['ik']['min_position_error_m'] for c in diagnostics['candidates']
                          if c.get('ik', {}).get('min_position_error_m') is not None]
                residual = f'; best returned position residual {min(errors)*1000:.1f} mm' if errors else ''
                raise GraspPlanningError(
                    f'No valid grasp IK in {planning_attempts} attempted candidates ({len(goals)} generated){residual}. '
                    'Check object position/orientation, joint limits and collisions; try placing the object closer.', diagnostics)
            diagnostics['stage'] = 'path'
            publish()
            raise GraspPlanningError('No collision-free grasp preview: ' + '; '.join(statuses), diagnostics)


def load_esdf(path):
    import torch
    from curobo.scene import VoxelGrid
    with np.load(path, allow_pickle=False) as data:
        grid = VoxelGrid(name='observed_scene', pose=data['grid_pose'].tolist(),
            dims=data['grid_dims'].tolist(), voxel_size=float(data['voxel_m']),
            feature_tensor=torch.as_tensor(data['esdf'], device='cuda'),
            feature_dtype=torch.float16 if data['esdf'].dtype == np.float16 else torch.float32)
        return grid, str(data['world_frame'])
