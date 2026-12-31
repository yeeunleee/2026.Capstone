"""Depth-only floor observations for the live camera and the saved-map mission."""
import base64
from collections import deque
from pathlib import Path
import sys
import threading
import time

from cv_bridge import CvBridge, CvBridgeError
from message_filters import ApproximateTimeSynchronizer, Subscriber
import cv2
import numpy as np
from rclpy.callback_groups import MutuallyExclusiveCallbackGroup
from rclpy.qos import qos_profile_sensor_data
from rclpy.time import Time
from scipy.spatial.transform import Rotation
from sensor_msgs.msg import CameraInfo, Image
from std_msgs.msg import String
from tf2_ros import TransformException

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / 'detection_skill' / 'web'))
from depth_candidates import find_depth_candidates, floor_observed_at, in_floor_search_area
from depth_stop_recorder import DepthStopRecorder
# 2026-12-08: optional YOLO + depth fusion; detection_skill/config/depth_fusion.json, default 'depth' = unchanged.
# [2026-12-09 00:3x 불꽃-2] YOLO shadow 다시 연결 (Codex 23:25/23:38 수정 위에 fusion 부분만 패치). 이전: backups/fusion-readd-20261209/before/
try:
    from fusion_candidates import MetaBuffer, ShadowLog, fuse, load_config as load_fusion_config
except Exception:   # a missing or broken fusion module must never stop depth-only operation
    load_fusion_config = lambda: {'mode': 'depth'}

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / 'slam_stack'))
from mount import Mount
from wrist_mask import gripper_mask


# [2026-12-09 03:5x 불꽃-2] 재판정 로그 (사용자: "재판정 로그도 넣어"). 정지 후 재확인·접근 단계의 Depth 판정을
# 프레임마다 control_center/runs/direct-recheck/approach-*.jsonl 에 남김 (기존에는 YOLO shadow 모드일 때만 남았음).
# 판정 자체는 바꾸지 않음. 이전 파일: robot_stack/backups/approach-log-20261209/orig/depth_mission_input.py
# [2026-12-09 05:1x 불꽃-2] 오매칭 재기준 막기 (사용자: "두번째 내리는 순간 시야에 약간 보이는데, 인지를 못함").
# 04:57 실패: 0.17 m 전진 중 대상(39x39 px)이 화면 아래로 빠져 missing -> 18 cm 반경 안의 작은 다른 점(27x18 px)이 잡혀
# odom 목표가 16 cm 앞으로 옮겨짐 -> 카메라를 내린 뒤 진짜 물체(1.00 m)는 새 목표에서 19 cm라 매칭 안 되고, 목표는 화면 밖.
# 목표에서 8 cm 넘게 튄 매칭은 같은 자리(4 cm 이내)에서 3번 잡힐 때까지 목표를 옮기지 않음 (nearby 판정은 그대로).
# 이전 파일: robot_stack/backups/reanchor-gate-20261209/orig/depth_mission_input.py
REANCHOR_JUMP_M = .08
REANCHOR_AGREE_M = .04
REANCHOR_CONFIRM = 3


class ApproachLog:
    KEEP = ('status', 'distance_m', 'expected_forward_m', 'pixel', 'candidate_index', 'candidate_xy', 'floor_visible',
            'trimmed_edges', 'camera_tf_synced', 'pose_source', 'candidate_frame', 'candidate_frame_xy',
            'reanchor_jump_m', 'reanchor_held')   # [불꽃-2] 재기준 보류 기록

    def __init__(self):
        self.folder = Path(__file__).resolve().parent / 'runs' / 'direct-recheck'
        self.file = None

    def write(self, stamp_ns, frame, target_xy, radius, base_point, base_from_camera, report, candidates, sent):
        try:
            if self.file is None:
                self.folder.mkdir(parents=True, exist_ok=True)
                self.file = open(self.folder / time.strftime('approach-%Y%m%d-%H%M%S.jsonl'), 'a', buffering=1)
            T = np.asarray(base_from_camera, float) if base_from_camera is not None else None
            row = dict(
                t=round(time.time(), 3), stamp_ns=int(stamp_ns), sent=bool(sent),
                target=dict(frame=frame, xy=[round(float(v), 3) for v in target_xy], radius=float(radius)),
                expected_base_xy=None if base_point is None else [round(float(v), 3) for v in base_point[:2]],
                camera=None if T is None else dict(height_m=round(float(T[2, 3]), 3),
                                                    pitch_down_deg=round(float(np.degrees(np.arcsin(-T[2, 2]))), 1)),
                report={k: (np.asarray(report[k]).round(3).tolist() if k in ('candidate_xy', 'candidate_frame_xy', 'pixel')
                            else report[k]) for k in self.KEEP if k in report},
                n=None if candidates is None else len(candidates),
                cands=[dict(box=c['box'], d=c['distance_m'], xy=[round(float(v), 3) for v in c['center_base_m'][:2]],
                            **({'trim': True} if c.get('trimmed_edges') else {})) for c in candidates or []],
                structure_rejected=len(getattr(candidates, 'structure_rejected', ()) or ()))
            import json
            self.file.write(json.dumps(row, ensure_ascii=False) + '\n')
        except Exception:
            pass   # logging must never affect the mission


def transform_matrix(transform):
    q, t = transform.rotation, transform.translation
    matrix = np.eye(4, dtype=np.float32)
    matrix[:3, :3] = Rotation.from_quat([q.x, q.y, q.z, q.w]).as_matrix()
    matrix[:3, 3] = [t.x, t.y, t.z]
    return matrix


class DepthMissionInput:
    def __init__(self, node, transforms, observe, enabled, *, inspect_camera, arm_feedback,
                 approach_target=lambda: None, observe_approach=lambda *_: None, stationary_window=lambda: None):
        self.node, self.transforms, self.observe, self.enabled = node, transforms, observe, enabled
        self.inspect_camera, self.arm_feedback = inspect_camera, arm_feedback
        self.approach_target = approach_target
        self.observe_approach = observe_approach
        self.stationary_window = stationary_window
        self.stationary_anchor = None
        self.mount = None
        self.bridge = CvBridge()
        self.frames = deque(maxlen=24)
        self.frames_lock = threading.Lock()
        self.stopped = threading.Event()
        self.failure_reason = '동기화된 Depth 영상과 카메라 정보 대기'
        self.preview_frame = None
        self.recorder = DepthStopRecorder(node)
        self.approach_log = ApproachLog()   # [2026-12-09 불꽃-2] 재판정 로그
        self.anchor_pending = []   # [2026-12-09 불꽃-2] 목표에서 튄 매칭 후보 (odom)
        self.group = MutuallyExclusiveCallbackGroup()
        topic = '/camera/camera/aligned_depth_to_color'
        self.depth = Subscriber(node, Image, topic + '/image_raw', qos_profile=qos_profile_sensor_data,
                                callback_group=self.group)
        self.info = Subscriber(node, CameraInfo, topic + '/camera_info', qos_profile=qos_profile_sensor_data,
                               callback_group=self.group)
        self.sync = ApproximateTimeSynchronizer([self.depth, self.info], 8, 0.025)
        self.sync.registerCallback(self.receive)
        self.fusion = load_fusion_config()
        self.yolo = None
        self.fusion_log = None
        if self.fusion['mode'] in ('shadow', 'fused'):
            # YOLO 2D boxes come from the detection visualizer (needs the detection stack and input enabled);
            # without them every frame stays depth-only. 'shadow' only logs what fusion would have given.
            self.yolo = MetaBuffer()
            node.create_subscription(String, '/perception/annotated_rgb/meta', lambda m: self.yolo.add(m.data), 1)
            if self.fusion['mode'] == 'shadow':
                self.fusion_log = ShadowLog()
            node.get_logger().info(f"Depth 물체 후보: YOLO 결합 {self.fusion['mode']} 모드 (depth_fusion.json)")
        # Keep camera callbacks free while fitting the floor or waiting for the mission lock.
        self.worker = threading.Thread(target=self.run, name='mission-depth', daemon=True)
        self.worker.start()

    def close(self):
        self.stopped.set()
        self.worker.join(timeout=2.)

    def run(self):
        while not self.stopped.is_set():
            started = time.monotonic()
            try:
                self.process()
            except Exception as exc:
                self.failure_reason = 'Depth 관측 처리 오류'
                self.node.get_logger().warning(f'주행 Depth 관측 오류: {exc}', throttle_duration_sec=5.0)
            self.stopped.wait(max(0., .25 - (time.monotonic() - started)))

    def receive(self, depth, info):
        if (depth.encoding == '16UC1' and depth.header.frame_id == info.header.frame_id
                and (depth.width, depth.height) == (info.width, info.height)):
            with self.frames_lock:
                self.frames.append((depth, info))

    def preview(self, after):
        frame = self.preview_frame
        response = {'reason': self.failure_reason}
        if frame is not None:
            metadata, jpeg = frame
            response.update(metadata)
            if metadata['id'] != after:
                response['jpeg'] = jpeg
        return response

    def save_preview(self, meters, stamp, candidates, selected=None, approach=None):
        try:
            height, width = meters.shape
            scale = min(1., 640. / width)
            size = (round(width * scale), round(height * scale))
            depth = cv2.resize(meters, size, interpolation=cv2.INTER_NEAREST)
            image = cv2.applyColorMap(np.clip(depth * 85, 0, 255).astype(np.uint8), cv2.COLORMAP_TURBO)
            image[depth <= 0] = 0
            # [2026-12-09 불꽃-2] 벽 시각화 (사용자: "벽 시각화 가능해?"): pixels 0.5-1.8 m above the floor in light gray,
            # new candidates dropped for standing at the foot of such a structure as thin magenta boxes.
            # 이전 파일: robot_stack/backups/structure-footprint-20261209/orig/depth_mission_input.py
            structure = getattr(candidates, 'structure_mask', None)
            if structure is not None and structure.shape == meters.shape:
                # [2026-12-09 01:5x 불꽃-2] 회색 칠은 뺌 (사용자: "시각화화면 벽 흐릿하게하는건 없애고 원래대로 해줘"); 버린 후보 박스만 남김
                for x, y, w, h in getattr(candidates, 'structure_rejected', ()):
                    cv2.rectangle(image, (round(x * scale), round(y * scale)),
                                  (round((x + w) * scale), round((y + h) * scale)), (255, 0, 255), 2)
            nearby = approach.get('candidate_index') if approach else None
            for index, candidate in enumerate(candidates or []):
                x, y, w, h = candidate['box']
                left, top, right, bottom = (round(value * scale) for value in (x, y, x + w, y + h))
                chosen = index == selected or index == nearby
                color = (78, 234, 144) if chosen else (235, 218, 70)
                cv2.rectangle(image, (left, top), (right, bottom), color, 3 if chosen else 2)
                label = f'{index + 1}  {candidate["distance_m"]:.2f} m'
                if candidate.get('semantic'):
                    label += f' {candidate["semantic"][:12]}' + ('*' if candidate.get('source') == 'yolo' else '')
                anchor = (max(0, min(left, size[0] - 86)), max(12, top - 5))
                cv2.putText(image, label, anchor, cv2.FONT_HERSHEY_SIMPLEX, .45, (0, 0, 0), 3, cv2.LINE_AA)
                cv2.putText(image, label, anchor, cv2.FONT_HERSHEY_SIMPLEX, .45, color, 1, cv2.LINE_AA)
            if approach and approach.get('pixel'):
                pixel = tuple(round(value * scale) for value in approach['pixel'])
                cv2.drawMarker(image, pixel, (16, 16, 16), cv2.MARKER_CROSS, 18, 4, cv2.LINE_AA)
                cv2.drawMarker(image, pixel, (255, 255, 255), cv2.MARKER_CROSS, 18, 2, cv2.LINE_AA)
            ok, jpeg = cv2.imencode('.jpg', image, [cv2.IMWRITE_JPEG_QUALITY, 78])
            if ok:
                metadata = {'id': str(stamp.nanoseconds), 'captured_at': stamp.nanoseconds * 1e-9,
                            'floor': candidates is not None, 'count': len(candidates or []), 'selected': selected,
                            'approach': approach}
                self.preview_frame = metadata, base64.b64encode(jpeg).decode('ascii')
        except cv2.error as exc:
            self.node.get_logger().warning(f'주행 Depth 미리보기 오류: {exc}', throttle_duration_sec=5.0)

    @staticmethod
    def _planar(map_tf):
        if map_tf is None:
            return None
        try:
            m = transform_matrix(map_tf.transform)
            return [m[0, 3], m[1, 3], float(np.arctan2(m[1, 0], m[0, 0]))]
        except Exception:
            return None

    def stationary_camera_transform(self, frame_id):
        if frame_id != 'camera_color_optical_frame':
            return None
        arm = self.arm_feedback()
        if not arm['connected'] or not arm['stationary']:
            return None
        if self.mount is None:
            self.mount = Mount()
        return self.mount.optical(arm['joints_deg'])

    def approach_position(self, stamp, frame, point):
        pose = transform_matrix(self.transforms.lookup_transform('base_link', frame, stamp).transform)
        return pose[:3, :3] @ [*point, 0.] + pose[:3, 3]

    def stationary_target_transform(self, frame, window, now, monotonic_now):
        key = frame, window
        if self.stationary_anchor is not None and self.stationary_anchor[0] == key:
            return self.stationary_anchor[1]
        self.stationary_anchor = None
        try:
            latest = self.transforms.lookup_transform('base_link', frame, Time())
        except TransformException:
            return None
        transform_age = (now - Time.from_msg(latest.header.stamp)).nanoseconds * 1e-9
        # Anchor to a fresh base pose published since the current stop began.
        if not 0. <= transform_age <= min(.75, monotonic_now - window[1]):
            return None
        pose = transform_matrix(latest.transform)
        self.stationary_anchor = key, pose
        return pose

    def approach_preview(self, base_point, radius, depth, intrinsics, base_from_camera, candidates):
        if base_point is None:
            return {'status': 'waiting_pose'}
        report = {'distance_m': round(float(np.linalg.norm(base_point[:2])), 2),
                  'expected_forward_m': float(base_point[0])}
        camera_point = base_from_camera[:3, :3].T @ (base_point - base_from_camera[:3, 3])
        height, width = depth.shape
        if camera_point[2] > 0:
            u, v = (intrinsics @ camera_point)[:2] / camera_point[2]
            if 0 <= u < width and 0 <= v < height:
                report['pixel'] = [float(u), float(v)]

        # Follow the closest candidate to the expected target when several are in range.
        nearest = min(((float(np.linalg.norm(candidate['center_base_m'][:2] - base_point[:2])), index)
                       for index, candidate in enumerate(candidates or [])), default=None)
        if nearest is not None and nearest[0] <= radius:
            index = nearest[1]
            candidate = candidates[index]
            report.update(status='nearby', candidate_index=index, candidate_xy=candidate['center_base_m'][:2],
                          trimmed_edges=bool(candidate.get('trimmed_edges')))
        elif 'pixel' not in report:
            report['status'] = 'outside_image'
        elif gripper_mask(width, height)[int(v), int(u)]:
            report['status'] = 'gripper_overlap'
        elif not in_floor_search_area(*base_point[:2]):
            report['status'] = 'outside_search'
        else:
            report['status'] = 'floor_unavailable' if candidates is None else 'missing'
            if candidates is not None:
                report['floor_visible'] = floor_observed_at(depth, intrinsics, base_from_camera, base_point[:2])
        return report

    def process(self):
        inspecting = self.inspect_camera()
        approach = self.approach_target() if inspecting else None
        window = self.stationary_window() if approach is not None else None
        if window is None:
            self.stationary_anchor = None
        if approach is not None:
            frame, target_xy, radius = approach
        mission_input = approach is None and self.enabled()
        if not mission_input and not inspecting:
            with self.frames_lock:
                self.frames.clear()
            self.failure_reason = '주행용 Depth 관측이 비활성 상태입니다.'
            return
        now = self.node.get_clock().now()
        monotonic_now = time.monotonic()
        with self.frames_lock:
            frames = tuple(self.frames)
        failure = '동기화된 Depth 영상과 카메라 정보 대기' if not frames else '유효시간 안의 Depth 프레임 대기'
        base_only = None
        camera_only = None
        approach_wait = None
        base_point = None
        base_from_target = None
        map_tf = None
        stamped_camera_pose = False
        stationary_pose = False
        stationary_checked = False
        for depth, info in reversed(frames):
            stamp = Time.from_msg(depth.header.stamp)
            age = (now - stamp).nanoseconds * 1e-9
            if not 0. <= age <= .75:
                continue
            if window is not None and not stationary_checked and monotonic_now - age >= window[0]:
                stationary_checked = True
                camera_pose = self.stationary_camera_transform(depth.header.frame_id)
                if camera_pose is None:
                    self.stationary_anchor = None
                else:
                    base_from_target = self.stationary_target_transform(frame, window, now, monotonic_now)
                    if base_from_target is not None:
                        base_from_camera = camera_pose
                        base_point = base_from_target[:3, :3] @ [*target_xy, 0.] + base_from_target[:3, 3]
                        stationary_pose = True
                        break
            if age < .06:
                continue
            if inspecting and camera_only is None:
                camera_only = depth, info, stamp
            try:
                base_tf = self.transforms.lookup_transform('base_link', depth.header.frame_id, stamp)
            except TransformException:
                failure = 'Depth 촬영 시각의 카메라 좌표 변환 대기'
                continue
            base_from_camera = transform_matrix(base_tf.transform)
            if approach is not None:
                try:
                    base_from_target = transform_matrix(self.transforms.lookup_transform('base_link', frame, stamp).transform)
                except TransformException as exc:
                    if approach_wait is None:
                        approach_wait = depth, info, stamp, base_from_camera, exc
                    continue
                base_point = base_from_target[:3, :3] @ [*target_xy, 0.] + base_from_target[:3, 3]
            if not mission_input:
                stamped_camera_pose = True
                break
            try:
                map_tf = self.transforms.lookup_transform('map', 'base_link', stamp)
            except TransformException:
                if base_only is None:
                    base_only = (depth, info, stamp, base_from_camera)
                continue
            break
        else:
            if approach_wait is not None:
                depth, info, stamp, base_from_camera, error = approach_wait
                stamped_camera_pose = True
                failure = '촬영 시각의 대상 좌표 변환 대기'
                self.node.get_logger().warning(
                    f'{failure} ({frame} → base_link, {stamp.nanoseconds} ns): {error}', throttle_duration_sec=5.0)
            elif base_only is not None:
                depth, info, stamp, base_from_camera = base_only
            elif camera_only is not None:
                depth, info, stamp = camera_only
                base_from_camera = self.stationary_camera_transform(depth.header.frame_id)
            else:
                self.failure_reason = failure
                return
        # A pending target transform can still arrive while this exposure is fresh.
        if approach is None or base_point is not None or not stamped_camera_pose:
            with self.frames_lock:
                self.frames = deque(((d, i) for d, i in self.frames if Time.from_msg(d.header.stamp) > stamp),
                                    maxlen=self.frames.maxlen)
        try:
            raw_mm = self.bridge.imgmsg_to_cv2(depth, 'passthrough')
            meters = raw_mm.astype(np.float32) * 0.001
            if base_from_camera is None:
                self.failure_reason = '손목 카메라 좌표 대기 · PiPER 연결과 팔 정지 상태 확인'
                if window is not None and not self.stopped.is_set():
                    age = (self.node.get_clock().now() - stamp).nanoseconds * 1e-9
                    self.observe_approach(approach, {'status': 'waiting_stationary_pose', 'stationary_window': window},
                                          stamp.nanoseconds, age, time.monotonic())
                self.save_preview(meters, stamp, None)
                return
            intrinsics = np.asarray(info.k, dtype=np.float32).reshape(3, 3)
            recheck_target = None
            if approach is not None:
                if not (stamped_camera_pose or stationary_pose):
                    try:
                        base_point = self.approach_position(stamp, frame, target_xy)
                    except TransformException:
                        pass
                elif base_point is not None:
                    recheck_target = (base_point[:2], radius)
            candidates = find_depth_candidates(meters, intrinsics, base_from_camera, recheck_target=recheck_target)
            if self.yolo is not None:
                try:
                    detections = self.yolo.nearest(stamp.nanoseconds * 1e-9, self.fusion['stamp_tol_s'])
                    fused = fuse(candidates, detections, meters, intrinsics, base_from_camera,
                                 recheck_target=recheck_target, cfg=self.fusion)
                    if self.fusion_log is not None:   # shadow: log only, the mission keeps the depth result
                        context = 'approach' if approach is not None else ('mission' if mission_input else 'inspect')
                        self.fusion_log.record(stamp.nanoseconds, context, candidates, fused, detections,
                                               len(self.yolo.items))
                    else:
                        candidates = fused
                except Exception as exc:
                    self.node.get_logger().warning(f'YOLO 결합 오류 (Depth 결과 사용): {exc}', throttle_duration_sec=10.0)
            if approach is not None:
                report = self.approach_preview(base_point, radius, meters, intrinsics, base_from_camera, candidates)
                report['camera_tf_synced'] = stamped_camera_pose
                if stationary_pose:
                    report.update(pose_source='stationary_feedback', stationary_window=window)
                if self.fusion_log is not None:
                    self.fusion_log.approach_frame(stamp.nanoseconds, report, candidates)
                mission_report = report if stamped_camera_pose or stationary_pose else None
                if window is not None and (mission_report is None or report['status'] == 'waiting_pose'):
                    mission_report = {'status': 'waiting_stationary_pose', 'stationary_window': window}
                sent = mission_report is not None and not self.stopped.is_set()
                if sent:
                    if frame == 'odom' and mission_report['status'] == 'nearby' and base_from_target is not None:
                        point = base_from_target[:3, :3].T @ ([*report['candidate_xy'], 0.] - base_from_target[:3, 3])
                        # Hold an anchor jump until the shifted position is observed repeatedly.
                        xy = point[:2].tolist()
                        jump = float(np.hypot(xy[0] - target_xy[0], xy[1] - target_xy[1]))
                        if jump <= REANCHOR_JUMP_M:
                            self.anchor_pending = []
                            report.update(candidate_frame=frame, candidate_frame_xy=xy)
                        else:
                            self.anchor_pending = [q for q in self.anchor_pending
                                                   if np.hypot(q[0] - xy[0], q[1] - xy[1]) <= REANCHOR_AGREE_M] + [xy]
                            report['reanchor_jump_m'] = round(jump, 3)
                            if len(self.anchor_pending) >= REANCHOR_CONFIRM:
                                self.anchor_pending = []
                                report.update(candidate_frame=frame, candidate_frame_xy=xy)
                            else:
                                report['reanchor_held'] = True
                    age = (self.node.get_clock().now() - stamp).nanoseconds * 1e-9
                    self.observe_approach(approach, mission_report, stamp.nanoseconds, age, time.monotonic())
                self.approach_log.write(stamp.nanoseconds, frame, target_xy, radius, base_point, base_from_camera,
                                        {**report, **mission_report} if sent else report, candidates, sent)
                self.failure_reason = failure if base_point is None else ''
                self.save_preview(meters, stamp, candidates, approach=report)
                return
            if candidates is None:
                self.failure_reason = 'Depth 바닥 평면 검증 실패'
                if self.fusion_log is not None and mission_input:
                    self.fusion_log.mission_frame(stamp.nanoseconds, self._planar(map_tf), None, None, None, 'no_floor')
                self.save_preview(meters, stamp, candidates)
                return
            # Idle inspection uses the raw camera result. Only mission-ready frames can update mission input.
            if not mission_input or (inspecting and map_tf is None):
                self.failure_reason = ''
                self.save_preview(meters, stamp, candidates)
                return
            if candidates:
                if map_tf is None:
                    self.failure_reason = 'Depth 물체 후보는 있지만 촬영 시각의 지도 좌표 변환 대기'
                    if self.fusion_log is not None and mission_input:
                        self.fusion_log.mission_frame(stamp.nanoseconds, None, candidates, None, None, 'no_map_tf')
                    self.save_preview(meters, stamp, candidates)
                    return
                map_from_base = transform_matrix(map_tf.transform)
        except (ValueError, CvBridgeError, cv2.error) as exc:
            self.failure_reason = 'Depth 영상 또는 카메라 보정 처리 오류'
            self.node.get_logger().warning(f'주행 Depth 관측 오류: {exc}', throttle_duration_sec=5.0)
            return
        rows = []
        for index, candidate in enumerate(candidates):
            x, y, z = map_from_base[:3, :3] @ candidate['center_base_m'] + map_from_base[:3, 3]
            # The common label lets the existing tracker associate by location.
            # The score marks a valid depth candidate, not a semantic prediction.
            rows.append(dict(label='Depth 물체', score=1.0, x=float(x), y=float(y), z=float(z), candidate_index=index))
            if 'source' in candidate:   # fused mode only; the tracker still associates on the common label
                rows[-1].update(source=candidate['source'], semantic=candidate.get('semantic'))
        if candidates:
            self.recorder.add(raw_mm, stamp.nanoseconds, intrinsics, base_from_camera,
                              map_from_base, candidates, rows)
        age = (self.node.get_clock().now() - stamp).nanoseconds * 1e-9
        if self.stopped.is_set():
            return
        self.failure_reason = '처리한 Depth 관측을 미션에 전달하는 중'
        decision = self.observe(rows, (depth.header.stamp.sec, depth.header.stamp.nanosec), age,
                                validated_floor=True, queued_at=time.monotonic())
        if decision is False:
            self.failure_reason = '미션 전달 시점에 Depth 관측의 유효시간 초과 또는 관측 비활성'
        else:
            self.failure_reason = ''
        selected = decision.get('candidate_index') if decision else None
        self.save_preview(meters, stamp, candidates, selected)
        if self.fusion_log is not None:
            self.fusion_log.mission_frame(stamp.nanoseconds, self._planar(map_tf), candidates, rows, decision)
        if selected is not None:
            frame = self.preview_frame
            self.recorder.stop(selected, frame[1] if frame else None,
                               {k: decision.get(k) for k in ('x', 'y', 'z', 'candidate_index')})
