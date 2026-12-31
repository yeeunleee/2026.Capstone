"""Interactive file-backed grasp review. No CAN, camera or GPU access."""
from __future__ import annotations

import argparse
import os
from pathlib import Path
import time
import webbrowser

import numpy as np
from scipy.spatial.transform import Rotation

from .diagnostics import atomic_json, load_json
from .frames import DepthFrame
from .review_geometry import ReviewGeometry, gripper_segments


COLORS = {'untried': (148, 163, 184), 'ik_running': (56, 189, 248),
          'ik_failed': (248, 113, 113), 'path_running': (250, 204, 21),
          'path_failed': (251, 146, 60), 'selected': (74, 222, 128),
          'closing_failed': (255, 140, 60),
          'gripper_failed': (255, 140, 60),
          'budget_excluded': (167, 139, 250),
          'threshold': (100, 116, 139), 'outside_topk': (167, 139, 250)}
STATES = {'untried': '미검사', 'ik_running': 'IK 검사 중', 'ik_failed': 'IK 실패',
          'path_running': '경로 검사 중', 'path_failed': '경로 실패', 'selected': '선택됨',
          'closing_failed': '닫힘 실패', 'gripper_failed': '그리퍼 충돌',
          'threshold': '점수 미달', 'outside_topk': '선택 제외', 'budget_excluded': '40개 계획 상한 제외'}
STAGES = {'preflight': '설정 확인', 'capture': '촬영', 'snapshot': '저장 영상 읽기',
          'import': '베이스 좌표 변환', 'pipeline': '장면 처리', 'input': '입력 저장',
          'map': '충돌 지도 생성', 'select': '물체 분리', 'grasp': '후보 생성',
          'planning_map': '대상 주변 15 mm를 제외한 경로 지도 생성',
          'object_selection': '화면에서 파지할 물체 선택 대기',
          'plan': 'IK / 경로 계획', 'path': '경로 계획', 'inverse_kinematics': 'IK 검사',
          'execution-check': '실행 검사', 'execute': '실행 중', 'failed': '실패',
          'blocked': '실행 차단', 'preview': '미리보기 완료', 'complete': '계획 완료',
          'closing_sweep': '닫힘 검사', 'gripper_collision': '열린 그리퍼 충돌 검사',
          'completed': '실행 완료', 'interrupted': '중단됨', 'return': '촬영 자세 복귀',
          'incomplete': '남은 물체 있음', 'empty': '대상 없음', 'unpickable': '집을 수 있는 대상 없음'}
FILTERS = ('계획 후보', '전체 원본', '점수 미달', '선택 제외', 'IK 실패', '경로 실패', '그리퍼 충돌', '계획 상한 제외')


def archive(path: Path) -> dict:
    if not path.is_file():
        return {}
    try:
        with np.load(path, allow_pickle=False) as data:
            return {key: data[key].copy() for key in data.files}
    except (OSError, ValueError, EOFError):
        return {}


def candidate_rows(grasps: dict, raw: dict, diagnostics: dict, plan: dict) -> list[dict]:
    """Join raw IDs, top-k ranks and actual attempts without inventing results."""
    attempts = {int(item['index']): item for item in diagnostics.get('candidates', [])}
    raw_available = 'poses' in raw
    source = raw if raw_available else grasps
    poses, scores = source.get('poses', []), source.get('scores', [])
    ids = source.get('source_ids', np.arange(len(poses)))
    selected = list(np.asarray(raw.get('selected_source_ids', []), dtype=int)) if raw_available else list(ids)
    threshold = float(raw.get('threshold', .7))
    metadata = diagnostics.get('candidate_metadata', [])
    planned = diagnostics.get('planning_order')
    priority = plan.get('candidate_selection', {}).get('priority_order', [])
    if not priority and metadata:
        from .candidate_selection import priority_order
        priority = priority_order([m['score'] for m in metadata], [m['view_angle_deg'] for m in metadata],
                                  [m['eligible'] for m in metadata]).tolist()
    rows = []
    for pose, score, source_id in zip(poses, scores, ids):
        rank = selected.index(int(source_id)) if int(source_id) in selected else None
        attempt = attempts.get(rank, {})
        meta = metadata[rank] if rank is not None and rank < len(metadata) else {}
        if rank is None:
            state = 'threshold' if score < threshold else 'outside_topk'
        elif attempt.get('status') in ('closing_failed', 'gripper_failed'):
            state = attempt['status']
        elif plan.get('goalset_index') == rank or diagnostics.get('selected_index') == rank:
            state = 'selected'
        elif attempt.get('status') in COLORS:
            state = attempt['status']
        elif attempt.get('failed_stage') == 'inverse_kinematics':
            state = 'ik_failed'
        elif attempt.get('failed_stage') == 'path':
            state = 'path_failed'
        elif planned is not None and rank not in planned:
            state = 'budget_excluded'
        else:
            state = 'untried'
        rows.append(dict(pose=np.asarray(pose), score=float(score), source_id=int(source_id),
                         rank=rank, priority_rank=priority.index(rank) if rank in priority else None,
                         view_angle_deg=meta.get('view_angle_deg'),
                         attempt=attempt, state=state, raw_available=raw_available))
    return sorted(rows, key=lambda row: (row['priority_rank'] if row['priority_rank'] is not None else len(rows), -row['score']))


def filtered_rows(rows: list[dict], mode: str) -> list[dict]:
    if mode in ('상위 20개', '계획 후보'):
        if mode == '계획 후보':
            return [row for row in rows if row['rank'] is not None and row['state'] not in ('budget_excluded', 'gripper_failed')]
        return [row for row in rows if row['rank'] is not None]
    state = {'점수 미달': 'threshold', '상위 20개 제외': 'outside_topk',
             '선택 제외': 'outside_topk', '계획 상한 제외': 'budget_excluded',
             'IK 실패': 'ik_failed', '경로 실패': 'path_failed', '그리퍼 충돌': 'gripper_failed'}.get(mode)
    return [row for row in rows if row['state'] == state] if state else rows


def quat(matrix) -> np.ndarray:
    return Rotation.from_matrix(np.asarray(matrix)[:3, :3]).as_quat()[[3, 0, 1, 2]]


def fmt(value, scale=1., digits=2) -> str:
    return '미기록' if value is None else f'{float(value)*scale:.{digits}f}'


class RunViewer:
    def __init__(self, server, run: Path, *, robot: Path | None = None):
        self.server = server
        self.run = Path(run).resolve()
        self.batch_root = self.run
        self.pipeline = self.run/'pipeline' if (self.run/'pipeline').is_dir() or not (self.run/'frame.npz').exists() else self.run
        self.robot_override = robot
        self.geometry = None
        self.model_path = None
        self.start_robot = self.probe_robot = None
        self.frame = None
        self.frame_signature = None
        self.rgb_signature = None
        self.map_signature = None
        self.fingerprint = None
        self.rows = []
        self.labels = {}
        self.plan = self.context = self.pick = self.selection = self.diagnostics = {}
        self.floor_z = None
        self.target_root = None
        self.detail_root = None
        self.cloud_handle = None
        self.planning_clouds = {}
        self.object_handle = None
        self.capture_spheres = None
        self.last_row_key = None
        self.dirty = True
        self.last_play_time = time.monotonic()
        self.sphere_mesh = None
        gui = server.gui
        gui.configure_theme(dark_mode=True, control_width='large', show_logo=False,
                            show_share_button=False, brand_color=(56, 189, 248))
        gui.main_panel.dock_left()
        gui.add_markdown('## RGB-D 파지 진단\n마우스로 회전·확대하고 후보를 선택하세요.')
        self.summary = gui.add_markdown('실행 데이터를 기다리는 중…')
        self.object_select = gui.add_dropdown('물체', ('기다리는 중',))
        self.mode = gui.add_dropdown('후보 필터', FILTERS)
        self.candidate_select = gui.add_dropdown('후보 선택', ('후보 없음',))
        self.overview = gui.add_markdown('')
        tabs = gui.add_tab_group()
        with tabs.add_tab('후보 / IK'):
            self.detail = gui.add_markdown('후보가 생성되면 자세와 IK 결과가 표시됩니다.')
            self.joints = gui.add_markdown('')
            self.constraints = gui.add_markdown('')
        with tabs.add_tab('영상 / 목록'):
            self.rgb_image = gui.add_image(np.zeros((240, 320, 3), dtype=np.uint8),
                label='촬영 RGB 원본 (native depth와 픽셀 좌표가 다름)', visible=False)
            self.depth_image = gui.add_image(np.zeros((240, 320, 3), dtype=np.uint8), label='Native depth / 물체 영역')
            self.table = gui.add_markdown('')
        with tabs.add_tab('계획 재생'):
            gui.add_markdown('저장된 **계획 궤적** 재생입니다. 실제 로봇 제어와 연결되지 않습니다.')
            self.phase = gui.add_dropdown('구간', ('approach', 'grasp', 'lift'))
            self.play = gui.add_checkbox('계획 재생', False)
            self.seek = gui.add_slider('진행 [%]', min=0., max=100., step=.1, initial_value=0.)
            self.playback_info = gui.add_markdown('성공한 궤적이 없습니다.')
            self.plot = gui.add_image(np.zeros((240, 320, 3), dtype=np.uint8), label='관절 궤적과 제한', visible=False)
        with gui.add_folder('표시 옵션'):
            self.show_robot = gui.add_checkbox('촬영 당시 로봇', True)
            self.show_spheres = gui.add_checkbox('검사에 사용한 충돌 구', False)
            self.show_map = gui.add_checkbox('관측 장면 점군', True)
            self.show_planning_map = gui.add_checkbox('대상 제외 후 경로 장면', False)
            self.show_excluded = gui.add_checkbox('경로 지도에서 제외한 점', False)
            self.show_input = gui.add_checkbox('모델 전처리 입력 점군', False)
            self.show_labels = gui.add_checkbox('후보 번호', True)
            gui.add_button('화면 중심 맞추기').on_click(lambda _: self.center_camera())
        for handle in (self.object_select, self.mode, self.candidate_select, self.phase, self.play,
                       self.seek, self.show_robot, self.show_spheres, self.show_map,
                       self.show_input, self.show_labels, self.show_planning_map, self.show_excluded):
            handle.on_update(lambda _: self.mark_dirty())
        gui.add_markdown('빨강: IK 실패 · 주황: 경로 실패 · 초록: 선택 · 회색: 미검사\n\n'
                         '**충돌 장면:** 로봇 충돌 구 + 바닥 + 대상/주변 15 mm를 제외한 ESDF. '
                         'Scout·바구니 전용 고정 모델은 이 파지 명령에 등록되어 있지 않습니다.')
        self.server.scene.add_frame('/base_link', axes_length=.12, axes_radius=.003)
        self.server.scene.add_label('/base_link/label', 'base_link [m]', position=(0., 0., .02))
        self.server.scene.set_up_direction('+z')
        self.server.initial_camera.position = (.95, -.95, .65)
        self.server.initial_camera.look_at = (.3, 0., -.05)

    def mark_dirty(self):
        self.dirty = True

    def center_camera(self):
        target = (.35, 0., -.08)
        if self.rows:
            target = tuple(np.mean([row['pose'][:3, 3] for row in self.rows], axis=0))
        for client in self.server.get_clients().values():
            client.camera.look_at = target
            client.camera.position = np.asarray(target)+[.65, -.8, .65]

    def file_signature(self):
        files = [self.batch_root/'batch.json', self.run/'pick.json', self.run/'live.json', self.run/'base-frame.npz', self.run/'rgb.png',
                 self.pipeline/'live.json', self.pipeline/'selection.json', self.pipeline/'pipeline.json',
                 self.pipeline/'frame.npz', self.pipeline/'map/map.npz', self.pipeline/'review-context.json']
        files.extend(self.pipeline.glob('candidates/*/*.json'))
        files.extend(self.pipeline.glob('candidates/*/*.npz'))
        files.extend(self.pipeline.glob('model/*'))
        return tuple((str(path), path.stat().st_mtime_ns, path.stat().st_size)
                     for path in files if path.is_file())

    def refresh(self):
        batch = load_json(self.batch_root/'batch.json')
        active = batch.get('active_cycle')
        if isinstance(active, str):
            cycle = (self.batch_root/active).resolve()
            if cycle.is_relative_to(self.batch_root/'cycles') and cycle.is_dir() and cycle != self.run:
                self.run, self.pipeline = cycle, cycle/'pipeline'
                self.frame_signature = self.rgb_signature = self.map_signature = None
        # pick-rgbd creates pipeline/ after the viewer starts.
        if (self.run/'pipeline').is_dir():
            self.pipeline = self.run/'pipeline'
        signature = self.file_signature()
        if signature != self.fingerprint:
            self.fingerprint = signature
            self.load()
            self.dirty = True
        row = self.labels.get(self.candidate_select.value, {})
        playback_phases = self.plan.get('phases', {}) or row.get('attempt', {}).get('partial_phases', {})
        if self.play.value and playback_phases:
            elapsed = time.monotonic()-self.last_play_time
            trajectory = playback_phases.get(self.phase.value, {})
            times = trajectory.get('time_s', [0., 1.])
            self.seek.value = (self.seek.value+100*elapsed/max(float(times[-1]), .01)) % 100
            self.dirty = True
        self.last_play_time = time.monotonic()
        if self.dirty:
            self.dirty = False
            self.draw()

    def load(self):
        self.pick = load_json(self.run/'pick.json')
        self.selection = load_json(self.pipeline/'selection.json')
        self.context = load_json(self.pipeline/'review-context.json')
        folders = sorted(path.name for path in (self.pipeline/'candidates').glob('*') if path.is_dir())
        options = tuple(folders) or ('기다리는 중',)
        if self.object_select.options != options:
            self.object_select.options = options
        self.load_frame()
        self.load_robot()
        root_live = load_json(self.run/'live.json')
        pipeline_live = load_json(self.pipeline/'live.json')
        live = max((root_live, pipeline_live), key=lambda value: value.get('updated_at', 0))
        stage = self.pick.get('status') or live.get('stage', 'waiting')
        report = load_json(self.pipeline/'pipeline.json')
        if not self.pick and report.get('success') is False:
            stage = 'failed'
        error = self.pick.get('error') or report.get('error') or live.get('error')
        batch = load_json(self.batch_root/'batch.json')
        batch_note = ''
        if batch:
            batch_note = (f"연속 파지: {batch.get('picked_count', 0)}회 투하 · "
                          f"{STAGES.get(batch.get('status'), batch.get('status', ''))}\n\n")
        self.summary.content = (f'**{STAGES.get(stage, stage)}** · `{self.run.name}`\n\n'
                                + batch_note
                                + (f'{error}\n\n' if error else '')
                                + f'결과 폴더: `{self.run}`')

    def load_frame(self):
        rgb_path = self.run/'rgb.png'
        rgb_signature = rgb_path.stat().st_mtime_ns if rgb_path.is_file() else None
        if rgb_signature and rgb_signature != self.rgb_signature:
            import cv2
            rgb = cv2.imread(str(rgb_path))
            if rgb is not None:
                self.rgb_image.image = rgb[:, :, ::-1].copy()
                self.rgb_image.visible = True
                self.rgb_signature = rgb_signature
        path = self.pipeline/'frame.npz'
        if not path.exists():
            path = self.run/'base-frame.npz'
        signature = (str(path), path.stat().st_mtime_ns) if path.is_file() else None
        if signature and signature != self.frame_signature:
            self.frame = DepthFrame.load(path)
            self.frame_signature = signature
            t = self.frame.T_world_depth
            self.server.scene.add_camera_frustum('/camera', fov=1.05,
                aspect=self.frame.depth_m.shape[1]/self.frame.depth_m.shape[0], scale=.07,
                color=(56, 189, 248), wxyz=quat(t), position=t[:3, 3])
        map_path = self.pipeline/'map/map.npz'
        signature = map_path.stat().st_mtime_ns if map_path.is_file() else None
        if signature and signature != self.map_signature:
            data = archive(map_path)
            if 'surface_points' in data:
                points = data['surface_points'][::max(1, len(data['surface_points'])//30000)]
                z = np.clip((points[:, 2]+.25)/.8, 0., 1.)
                colors = np.column_stack((80+80*z, 120+80*z, 160+60*z)).astype(np.uint8)
                self.cloud_handle = self.server.scene.add_point_cloud('/scene', points,
                    colors=colors, point_size=.003, point_shape='circle')
                self.map_signature = signature

    def load_robot(self):
        from viser.extras import ViserUrdf
        snapshot = self.pipeline/'model/robot.yml'
        root_live = load_json(self.run/'live.json')
        path = snapshot if snapshot.exists() else self.robot_override or self.pick.get('robot') or root_live.get('robot')
        if path is None or Path(path) == self.model_path or not Path(path).is_file():
            return
        try:
            self.geometry = ReviewGeometry(Path(path))
            self.model_path = Path(path)
            if self.start_robot:
                self.start_robot.remove()
                self.probe_robot.remove()
            self.start_root = self.server.scene.add_frame('/capture_robot', show_axes=False)
            self.probe_root = self.server.scene.add_frame('/ik_robot', show_axes=False, visible=False)
            self.start_robot = ViserUrdf(self.server, self.geometry.urdf, root_node_name='/capture_robot',
                                        mesh_color_override=(.50, .62, .75, .48))
            self.probe_robot = ViserUrdf(self.server, self.geometry.urdf, root_node_name='/ik_robot',
                                        mesh_color_override=(.25, .85, .65, .75))
            physical = load_json(Path(path).with_name('physical_model.json'))
            self.floor_z = physical.get('floor_z_m')
            if self.floor_z is not None:
                self.server.scene.add_grid('/physical_floor', width=2., height=2., cell_size=.05,
                    section_size=.25, position=(0., 0., self.floor_z), plane_opacity=.12,
                    plane_color=(110, 130, 150))
        except Exception as exc:
            self.geometry = None
            self.detail.content = f'로봇 표시를 불러오지 못했습니다: {exc}'

    def draw(self):
        folder = self.pipeline/'candidates'/self.object_select.value
        grasps = archive(folder/'grasps.npz')
        raw = archive(folder/'raw-grasps.npz')
        diagnostics = load_json(folder/'planning-diagnostics.json') or load_json(folder/'planning-error.json')
        self.diagnostics = diagnostics
        self.plan = load_json(folder/'plan.json')
        self.rows = candidate_rows(grasps, raw, diagnostics, self.plan)
        visible = filtered_rows(self.rows, self.mode.value)
        previous = self.labels.get(self.candidate_select.value)
        previous_id = previous['source_id'] if previous else None
        self.labels = {}
        for row in visible:
            display_rank = row['priority_rank'] if row['priority_rank'] is not None else row['rank']
            rank = f'{display_rank+1:02}' if display_rank is not None else '--'
            source_id = f'#{row["source_id"]:03}' if row['raw_available'] else '원본 ID 미기록'
            angle = f' · 시선 {row["view_angle_deg"]:.1f}°' if row['view_angle_deg'] is not None else ''
            label = f'{rank} · {source_id} · {row["score"]:.3f}{angle} · {STATES[row["state"]]}'
            self.labels[label] = row
        options = tuple(self.labels) or ('후보 없음',)
        if self.candidate_select.options != options:
            self.candidate_select.options = options
            chosen = next((label for label, row in self.labels.items() if row['source_id'] == previous_id), options[0])
            self.candidate_select.value = chosen
        row = self.labels.get(self.candidate_select.value)
        checked = [item for item in diagnostics.get('candidates', []) if 'ik' in item]
        successes = sum(bool(item['ik'].get('success')) for item in checked)
        raw_text = str(len(raw['poses'])) if 'poses' in raw else '미기록'
        self.overview.content = (f'원본 **{raw_text}** → 보존 **{sum(r["rank"] is not None for r in self.rows)}**'
            + (f' → 계획 상한 **{diagnostics["max_planning_candidates"]}**' if 'max_planning_candidates' in diagnostics else '')
            + f' → IK **{successes}/{len(checked)} 성공**\n\n'
            + ('이전 실행: 원본 후보와 반환 IK 관절각 일부가 저장되지 않았습니다.' if not raw else ''))
        self.table.content = ('| 계획순위 | 원본 ID | 점수 | 시선각 | 상태 |\n|---:|---:|---:|---:|---|\n' + '\n'.join(
            f'| {(r["priority_rank"] if r["priority_rank"] is not None else r["rank"])+1 if r["rank"] is not None else "—"} | {r["source_id"] if r["raw_available"] else "미기록"} | {r["score"]:.3f} | {fmt(r["view_angle_deg"])} | {STATES[r["state"]]} |'
            for r in visible))
        if self.target_root:
            self.target_root.remove()
        self.target_root = self.server.scene.add_frame('/candidates', show_axes=False)
        for item in visible:
            name = f'/candidates/{item["source_id"]}'
            self.server.scene.add_line_segments(name, gripper_segments(item['pose']),
                colors=COLORS[item['state']], line_width=5. if item is row else 1.6)
            label = next(label for label, value in self.labels.items() if value is item)
            p = item['pose'] @ np.array([0., 0., .13, 1.])
            handle = self.server.scene.add_icosphere(name+'/pick', radius=.005,
                position=p[:3], color=COLORS[item['state']])
            handle.on_click(lambda _, value=label: self.select_candidate(value))
            if self.show_labels.value:
                self.server.scene.add_label(name+'/id', str(item['rank']+1 if item['rank'] is not None else f'#{item["source_id"]}'),
                                           position=p[:3])
        object_data = archive(folder/'object.npz')
        points = object_data.get('points', grasps.get('points'))
        if self.object_handle:
            self.object_handle.remove()
            self.object_handle = None
        if points is not None:
            self.object_handle = self.server.scene.add_point_cloud('/object', points[::max(1, len(points)//6000)],
                colors=(255, 181, 71), point_size=.004, point_shape='circle')
        processed = raw.get('processed_points')
        self.show_input.disabled = processed is None or not len(processed)
        if processed is not None and len(processed):
            self.server.scene.add_point_cloud('/model_input', processed, colors=(216, 180, 254),
                point_size=.004, visible=self.show_input.value)
        self.draw_depth(folder)
        if self.cloud_handle:
            self.cloud_handle.visible = self.show_map.value
        for name, path, key, color, visible in (
                ('planning_scene', folder/'planning-map/map.npz', 'surface_points', (96, 165, 250), self.show_planning_map.value),
                ('excluded_scene', folder/'target-exclusion.npz', 'excluded_points', (244, 114, 182), self.show_excluded.value)):
            data = archive(path)
            points = data.get(key)
            handle = self.planning_clouds.pop(name, None)
            if handle is not None:
                handle.remove()
            if points is not None and len(points):
                self.planning_clouds[name] = self.server.scene.add_point_cloud('/'+name, points[::max(1, len(points)//30000)],
                    colors=color, point_size=.004, point_shape='circle', visible=visible)
        if self.capture_spheres:
            self.capture_spheres.remove()
            self.capture_spheres = None
        if self.start_robot and self.frame:
            q = self.context.get('q_start_rad', self.frame.meta.get('q_capture'))
            if q is not None:
                values = dict(zip(self.context.get('joint_names', self.geometry.joint_names), q))
                self.start_robot.update_cfg(np.array([values[name] for name in self.start_robot.get_actuated_joint_names()]))
                if self.show_spheres.value and self.show_robot.value:
                    frames = self.geometry.transforms(q, list(values))
                    centers, radii, _ = self.geometry.spheres(frames)
                    self.capture_spheres = self.draw_spheres('/capture_spheres', centers, radii)
            self.start_root.visible = self.show_robot.value
        if self.detail_root:
            self.detail_root.remove()
        self.detail_root = self.server.scene.add_frame('/detail', show_axes=False)
        if self.probe_robot:
            self.probe_root.visible = False
        self.joints.content = self.constraints.content = ''
        if row:
            self.draw_candidate(row)
        else:
            self.detail.content = '표시할 후보가 없습니다. 후보 필터를 바꾸거나 생성을 기다리세요.'
        self.draw_playback()

    def select_candidate(self, label):
        if label in self.candidate_select.options:
            self.candidate_select.value = label
            self.dirty = True

    def draw_depth(self, folder):
        if self.frame is None:
            return
        import cv2
        image = cv2.applyColorMap(np.clip((self.frame.depth_m-.15)/1.35*255, 0, 255).astype(np.uint8), cv2.COLORMAP_TURBO)
        image[self.frame.depth_m == 0] = 0
        for index, obj in enumerate(self.selection.get('candidates', [])):
            x0, y0, x1, y1 = obj['box']
            color = (80, 255, 80) if folder.name == f'{index:03}' else (180, 180, 180)
            cv2.rectangle(image, (x0, y0), (x1, y1), color, 2)
            cv2.putText(image, f'object {index}', (x0, max(y0-6, 15)), cv2.FONT_HERSHEY_SIMPLEX, .5, color, 1)
        self.depth_image.image = image[:, :, ::-1].copy()

    def draw_candidate(self, row):
        attempt = row['attempt']
        ik = attempt.get('ik', {})
        target = attempt.get('goal_pose')
        transform = self.diagnostics.get('T_graspbase_tool', self.context.get('T_graspbase_tool'))
        if transform is None and self.geometry:
            value = self.model_path.with_name('graspbase_to_tcp.json')
            if value.is_file():
                import json
                transform = json.loads(value.read_text())
        if target is None and transform is not None:
            target = row['pose'] @ np.asarray(transform)
        pos = ik.get('min_position_error_m')
        rot = ik.get('min_rotation_error')
        pos_limit = ik.get('position_tolerance_m', self.diagnostics.get('position_tolerance_m', .005))
        rot_limit = ik.get('orientation_tolerance', self.diagnostics.get('orientation_tolerance', .05))
        feasibility = {True: '통과', False: '실패', None: '미기록'}.get(ik.get('constraints_feasible'))
        gripper = attempt.get('gripper_collision_check', attempt.get('gripper_pose_check', {}))
        gripper_text = ('열린 그리퍼 검사: '+('통과' if gripper.get('ok') else '; '.join(gripper.get('reasons', [])))+'\n\n') if gripper else ''
        self.detail.content = (f'### 후보 #{row["source_id"]} · {STATES[row["state"]]}\n'
            f'점수 **{row["score"]:.4f}**\n\n'
            + (f'시선각 **{row["view_angle_deg"]:.1f}°** (60° 미만 우선)\n\n' if row['view_angle_deg'] is not None else '')
            + '| 검사 | 반환 오차 / 허용치 |\n|---|---|\n'
            f'| 위치 | {fmt(pos, 1000)} / {pos_limit*1000:.2f} mm |\n'
            f'| 회전 metric | {fmt(rot, digits=5)} / {rot_limit:.5f} |\n'
            f'| 충돌·관절 제약 | {feasibility} |\n\n'
            + (f'경로: {attempt.get("path_status", attempt.get("status", ""))}\n\n' if attempt.get('failed_stage') == 'path' else '')
            + ('위치 허용오차 초과.\n\n' if pos is not None and pos >= pos_limit else '')
            + ('회전 허용오차 초과.\n\n' if rot is not None and rot >= rot_limit else '')
            + gripper_text
            + '그리퍼 선은 생성 모델의 개략 형상입니다. 좌표축은 보정된 TCP 목표입니다.')
        if target is not None:
            target = np.asarray(target)
            self.server.scene.add_frame('/detail/target', axes_length=.055, axes_radius=.0015,
                position=target[:3, 3], wxyz=quat(target), origin_color=(255, 190, 60))
            self.server.scene.add_label('/detail/target/label', '목표 TCP', position=(0., 0., .055))
            axis = target[:3, 2]
            self.server.scene.add_line_segments('/detail/approach',
                np.array([[target[:3, 3]-.08*axis, target[:3, 3]],
                          [target[:3, 3], target[:3, 3]+[0., 0., .08]]]),
                colors=(56, 189, 248), line_width=3.)
        q = ik.get('returned_q_rad')
        if q is None or self.geometry is None:
            self.joints.content = '반환된 IK 관절각이 저장되지 않아 실패 자세를 복원할 수 없습니다.' if ik else ''
            return
        self.show_configuration(q, ik.get('joint_names'), target=target)

    def show_configuration(self, q, names=None, *, target=None):
        inspection = self.geometry.inspect(q, joint_names=names, floor_z=self.floor_z)
        names = names or self.geometry.joint_names
        values = dict(zip(names, q))
        self.probe_robot.update_cfg(np.array([values[name] for name in self.probe_robot.get_actuated_joint_names()]))
        self.probe_root.visible = True
        actual = inspection['frames'][self.geometry.tool]
        self.server.scene.add_frame('/detail/returned', axes_length=.055, axes_radius=.0015,
            position=actual[:3, 3], wxyz=quat(actual), origin_color=(74, 222, 128))
        self.server.scene.add_label('/detail/returned/label', '반환 / 계획 TCP', position=(0., 0., -.025))
        if target is not None:
            self.server.scene.add_line_segments('/detail/residual',
                np.array([[np.asarray(target)[:3, 3], actual[:3, 3]]]), colors=(248, 113, 113), line_width=5.)
        self.joints.content = ('| 관절 | 각도 [°] | 허용 범위 [°] | 여유 [°] |\n|---|---:|---|---:|\n' + '\n'.join(
            f'| {name} | {np.rad2deg(value):.1f} | {np.rad2deg(lo):.1f} … {np.rad2deg(hi):.1f} | {np.rad2deg(margin):.2f} |'
            for name, value, (lo, hi), margin in zip(self.geometry.joint_names, inspection['q_rad'],
                                                    self.geometry.limits, inspection['joint_margin_rad'])))
        pairs = inspection['nearest_pairs']
        self.constraints.content = ('**충돌 구 형상 재검사** · 원래 solver 판정과 별도\n\n'
            '| 링크 쌍 | 구 사이 여유 [mm] |\n|---|---:|\n' + '\n'.join(
                f'| {pair["a"]} / {pair["b"]} | {pair["gap_m"]*1000:.2f} |' for pair in pairs[:5]))
        if inspection['floor_violations']:
            self.constraints.content += '\n\n바닥 침범: '+', '.join(
                f'{item["link"]} {item["gap_m"]*1000:.1f} mm' for item in inspection['floor_violations'])
        self.constraints.content += '\n\n음수는 구 겹침입니다. 관측 ESDF의 링크별 원인은 기록된 solver metric이 있을 때만 판정합니다.'
        if self.show_spheres.value:
            colors = np.tile((100, 180, 240), (len(inspection['radii']), 1)).astype(np.uint8)
            for pair in pairs:
                if pair['gap_m'] < 0:
                    colors[pair['sphere_indices']] = (255, 75, 75)
            self.draw_spheres('/detail/spheres', inspection['centers'], inspection['radii'], colors)

    def draw_spheres(self, name, centers, radii, colors=(100, 180, 240)):
        import trimesh
        if self.sphere_mesh is None:
            self.sphere_mesh = trimesh.creation.icosphere(subdivisions=1)
        return self.server.scene.add_batched_meshes_simple(name, self.sphere_mesh.vertices,
            self.sphere_mesh.faces, np.tile([1., 0., 0., 0.], (len(radii), 1)),
            centers, batched_scales=radii, batched_colors=colors, opacity=.25, wireframe=True)

    def draw_playback(self):
        row = self.labels.get(self.candidate_select.value, {})
        phases = self.plan.get('phases', {}) or row.get('attempt', {}).get('partial_phases', {})
        trajectory = phases.get(self.phase.value)
        self.play.disabled = self.seek.disabled = not bool(trajectory)
        if not trajectory:
            self.playback_info.content = '성공한 궤적이 없습니다.'
            self.plot.visible = False
            return
        positions = np.asarray(trajectory['position'])
        times = np.asarray(trajectory['time_s'])
        index = min(round(self.seek.value/100*(len(positions)-1)), len(positions)-1)
        partial = '실패 후보의 부분 계획 · ' if not self.plan.get('phases') else ''
        self.playback_info.content = f'{partial}**{self.phase.value}** · {times[index]:.2f} / {times[-1]:.2f} s · 샘플 {index}/{len(positions)-1}'
        if self.play.value or self.seek.value > 0:
            if self.geometry:
                # Replace residual/spheres at the playback configuration.
                self.detail_root.remove()
                self.detail_root = self.server.scene.add_frame('/detail', show_axes=False)
                self.show_configuration(positions[index], trajectory['joint_names'])
        key = (str(self.plan.get('goalset_index')), row.get('source_id'), self.object_select.value, self.phase.value, len(positions))
        if getattr(self, 'plot_key', None) != key:
            self.plot_key = key
            from .review import trajectory_plot_image
            self.plot.image = trajectory_plot_image(trajectory, self.geometry)
        self.plot.visible = True


def serve(run: Path, *, port=0, open_browser=True, robot: Path | None = None):
    import viser
    run = Path(run).resolve()
    if not run.is_dir():
        raise ValueError(f'Run directory does not exist: {run}')
    server = viser.ViserServer(host='127.0.0.1', port=port, label='cuRobo · 파지 진단', verbose=False)
    url = f'http://127.0.0.1:{server.get_port()}'
    atomic_json(run/'viewer.json', dict(url=url, pid=os.getpid(), run=str(run), status='running'))
    print(f'3D grasp review: {url}', flush=True)
    viewer = RunViewer(server, run, robot=robot)
    if open_browser:
        webbrowser.open(url)
    try:
        while True:
            try:
                viewer.refresh()
            except Exception as exc:
                import traceback
                traceback.print_exc()
                viewer.summary.content = f'표시 데이터를 갱신하지 못했습니다: {exc}\n\n다음 갱신에서 재시도합니다.'
            time.sleep(.2)
    except KeyboardInterrupt:
        pass
    finally:
        server.stop()
        atomic_json(run/'viewer.json', dict(url=url, pid=os.getpid(), status='stopped'))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('run', type=Path)
    parser.add_argument('--port', type=int, default=0)
    parser.add_argument('--no-browser', action='store_true')
    parser.add_argument('--robot', type=Path)
    args = parser.parse_args()
    serve(args.run, port=args.port, open_browser=not args.no_browser, robot=args.robot)


if __name__ == '__main__':
    main()
