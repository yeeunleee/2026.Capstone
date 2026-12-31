"""Wrist camera poses for driving, intermediate approach, and pickup observation.

Uses the dashboard's single arm path, nothing new: offline plan (PreviewJobs, arm_default/pose_preview.py) and then
the /arm/return_to_default action, which does the permission, hold, execution and stop handling. Moving back up is a
plain default return. J5 + 25 deg tilts the D435 from 20 to 45 deg down (slam_stack/mount.py), as in the sim.
"""
import json
import threading
import time
from navigation_arm_interfaces.action import ReturnToDefault
import default_profiles
from preview_jobs import ArmPlanFeedbackError

ARM_PLAN_FEEDBACK_WAIT_S = 5.
ARM_START_POSE_ATTEMPTS = 4
BASE_RECOVERY_STABLE_S = .5
# J1–J6 measured error allowed around the saved driving reference, in degrees.
DRIVE_POSE_TOLERANCE_DEG = (2., 2., 2., 2., 3., 2.)
RETRYABLE_PLAN_FEEDBACK = {'joint_feedback', 'arm_status_feedback', 'stationary_samples', 'joint_motion', 'plan_joint_age'}


def wait(future, seconds):
    event = threading.Event(); future.add_done_callback(lambda _: event.set())
    if not event.wait(seconds): raise ValueError('팔 응답 시간 초과')
    return future.result()


class ArmCamera:
    def __init__(self, view, tol_deg=1.5):
        self.view, self.tol = view, float(tol_deg)
        self.thread = None; self.error = None
        self.cancel_requested = threading.Event()
        self.goal = None

    def busy(self): return bool(self.thread and self.thread.is_alive())

    def state(self):
        if self.busy(): return 'moving'
        if self.error: return 'failed'
        arm = self.view.arm.snapshot()
        joints = arm.get('joints_deg') or []
        drive = (arm.get('reference') or {}).get('joints_deg') or []
        if not arm.get('connected') or len(joints) != 6: return 'unknown'
        def near(target):
            return max(abs(current - goal) for current, goal in zip(joints, target)) <= self.tol
        if len(drive) == 6 and all(abs(current - goal) <= tolerance
                                    for current, goal, tolerance in zip(joints, drive, DRIVE_POSE_TOLERANCE_DEG)):
            return 'drive'
        try:
            park = default_profiles.park_joints_deg()
        except ValueError:
            return 'other' if len(drive) == 6 else 'unknown'
        if near(park): return 'look_down'
        if default_profiles.active() == 'camera_up' and near(default_profiles.pose('base')['joints_deg']):
            return 'approach'
        return 'other'

    def move(self, name):
        if self.busy(): return
        self.cancel_requested.clear()
        self.error = None
        self.thread = threading.Thread(target=self.run, args=(name,), daemon=True); self.thread.start()

    def cancel(self):
        self.cancel_requested.set()
        goal = self.goal
        if goal is not None: goal.cancel_goal_async()

    def check_cancelled(self):
        if self.cancel_requested.is_set() or getattr(self.view, 'stopped', False):
            raise InterruptedError('카메라 자세 변경 취소')

    def wait_for_stopped_base(self, stable_for=0.):
        deadline = time.monotonic() + 8
        stable_since = None
        while True:
            self.check_cancelled()
            base = self.view.base_state()
            now = time.monotonic()
            if base.get('fresh') and not base.get('moving') and not base.get('other_control'):
                if stable_since is None:
                    stable_since = now
                if now - stable_since >= stable_for:
                    return
            else:
                stable_since = None
            if now > deadline:
                raise ValueError('차체 정지 확인 시간 초과')
            self.cancel_requested.wait(.1)

    def start_pose_plan(self, jobs, target):
        deadline = time.monotonic() + ARM_PLAN_FEEDBACK_WAIT_S
        while True:
            self.check_cancelled()
            try:
                return jobs.start(self.view.arm.snapshot(), joints=target)
            except ArmPlanFeedbackError as exc:
                failed = set(exc.diagnostics.get('failed_checks') or ())
                remaining = deadline - time.monotonic()
                if (remaining <= 0 or not failed or not failed <= RETRYABLE_PLAN_FEEDBACK
                        or exc.diagnostics.get('link_enabled') is not True):
                    raise
                self.cancel_requested.wait(min(.1, remaining))

    def execute_pose(self, target):
        v = self.view
        plan_id = ''  # For the driving pose the action plans from the current joints.
        if target is not None:
            jobs = v.physical.jobs
            job = self.start_pose_plan(jobs, target)
            deadline = time.monotonic() + 120
            j = jobs.snapshot()
            while j.get('state') == 'running':
                self.check_cancelled()
                if time.monotonic() > deadline:
                    raise ValueError('카메라 자세 경로 계산 시간 초과')
                time.sleep(.1)
                j = jobs.snapshot()
            if j.get('state') != 'completed' or j.get('id') != job['id']:
                raise ValueError(j.get('message') or '카메라 자세 경로 계산 실패')
            plan_id = j['id']
        if not v.return_client.server_is_ready():
            raise ValueError('팔 이동 기능 연결 대기')
        self.check_cancelled()
        h = wait(v.return_client.send_goal_async(ReturnToDefault.Goal(execute=True, operator_confirmed=True, plan_id=plan_id)), 5.)
        if not h.accepted:
            raise ValueError('팔 이동 요청 거절 (다른 팔 작업 확인)')
        self.goal = h
        if self.cancel_requested.is_set():
            h.cancel_goal_async()
        result = wait(h.get_result_async(), 120.).result
        self.goal = None
        self.check_cancelled()
        return result

    def run(self, name):
        v = self.view
        try:
            target = None
            if name == 'look_down':
                target = default_profiles.park_joints_deg()
            elif name == 'approach':
                target = default_profiles.pose('base')['joints_deg']
            self.wait_for_stopped_base()
            self.cancel_requested.wait(.5)
            self.check_cancelled()
            v.ensure_arm_drivers()   # before planning: a plan captured before hold activation is refused
            recovered_base_feedback = False
            for attempt in range(ARM_START_POSE_ATTEMPTS):
                self.wait_for_stopped_base()
                result = self.execute_pose(target)
                if result.success:
                    return
                if (name == 'drive' and result.code == 'BASE_FEEDBACK_LOST' and result.stop_confirmed
                        and not recovered_base_feedback and attempt + 1 < ARM_START_POSE_ATTEMPTS):
                    recovered_base_feedback = True
                    v.node.get_logger().warning('Arm camera: 차체 정지 피드백 복구 후 현재 팔 자세에서 주행 복귀를 다시 계산합니다.')
                    self.wait_for_stopped_base(BASE_RECOVERY_STABLE_S)
                    stop_requested = getattr(getattr(v, 'returning', None), 'stop_requested', None)
                    if stop_requested is not None and stop_requested.is_set():
                        raise InterruptedError('카메라 자세 변경 취소')
                    continue
                if result.code != 'START_POSE_CHANGED' or result.motion_commands_sent:
                    raise ValueError(result.message or result.code)
                if attempt + 1 < ARM_START_POSE_ATTEMPTS:
                    v.node.get_logger().warning(
                        f'Arm camera: 시작 자세가 달라 최신 관절값으로 경로를 재계산합니다. ({attempt + 2}/{ARM_START_POSE_ATTEMPTS})')
                    self.cancel_requested.wait(.5)
            raise ValueError('재계획 후에도 시작 자세가 달라 카메라 이동을 시작하지 못했습니다.')
        except InterruptedError:
            pass
        except ArmPlanFeedbackError as exc:
            self.error = str(exc)
            diagnostics = json.dumps(exc.diagnostics, ensure_ascii=False)
            v.node.get_logger().error(f'Arm camera: {self.error} · ARM_PLAN_FEEDBACK {diagnostics}')
        except Exception as exc:
            self.error = str(exc); v.node.get_logger().error('Arm camera: ' + self.error)
        finally:
            self.goal = None
