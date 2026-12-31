# ROS 2 파지 skill

서버 경로: `~/capstone_release/robot_stack/grasp_skill`

다른 팀의 최신 `grasp_pipeline`를 독립 스냅샷으로 복사하고 ROS 2 Action으로 감쌌다.
로봇 작업을 재사용 가능한 skill이라고 부르는 것은 자연스럽다. 여기서의 구현 단위는
Codex skill이 아니라 **ROS 2 Action 서버**다. 상위 작업 관리자가 목표를 보내고,
진행 상태를 받으며, 취소하고, 결과를 확인할 수 있다.

## 어느 코드를 가져왔는가

| 비교 | rgbd_capture | grasp_pipeline |
|---|---|---|
| 마지막 주요 소스 변경 | 2026-11-05 | 2026-11-11 |
| 파지 후보 | 기존 top-down 방식 | GraspGenX |
| 경로 계획 | 기존 IK·경로 검사 | cuRobo Mapper / motion planner |
| 최근 실행 근거 | 11월 5일 카메라·보정 기록 | 11월 11일 접근 경로 417개 표본 실행 완료 |

`grasp_pipeline` README에도 `rgbd_capture`를 보존한 후속 구현이라고 명시돼 있다.
따라서 후속 구현을 선택했다. 최신 실행 JSON은 접근 단계만 완료했고, 물체를 잡고
들어 올린 성공 기록은 아니다. 일부 원본 README보다 실제 설정/실행 기록이 최신이다.

`upstream/grasp_pipeline/src/capstone_curobo/*.py`는 원본과 바이트 단위로 같다.
필요한 `rgbd_capture`, `piper_realsense`, cuRobo, GraspGenX 코드와
모델/가중치도 이 폴더 안에 복사했다. 원래 폴더에는 쓰지 않는다.
복사본의 모델 경로와 그 경로를 포함하는 무결성 기록만 새 위치로 옮겼다.
기존 보정 파일, 승인 필드, 관절 오프셋, 알고리즘, 실행 조건은 유지했다.

`source_manifest.json`에 원본 파일 해시, 복사 위치, 경로를 바꾼 메타데이터가 있다.
Python GPU 바이너리 의존성은 기존 `grasp_pipeline/.venv`의 site-packages를 읽기 전용으로
재사용한다. 별도 venv가 복사본 소스를 먼저 읽으며 원본 editable 등록 파일은 실행하지 않는다.
따라서 이 바이너리 환경을 삭제하면 재설치가 필요하다. 모델/코드 복사본은 독립적이다.
캐시와 출력은 이 skill 폴더 아래에 기록한다.

## 시작과 호출

빌드는 완료된 설치본을 제공한다. 다시 빌드하려면:

```bash
cd ~/capstone_release/robot_stack/grasp_skill
bash build.bash
```

서버가 이미 실행 중이면 다시 실행하지 않는다. 상태 확인:

```bash
bash run.bash health
```

서버 시작(기본은 실제 동작 비활성화):

```bash
bash run.bash server
```

다른 터미널에서 기록된 물체로 후보 생성 또는 경로 계획:

```bash
cd ~/capstone_release/robot_stack/grasp_skill
bash run.bash client examples/generate.json
bash run.bash client examples/plan.json
```

이 예제는 기존 기록을 복사한 테스트 입력이다. 현재 카메라 장면을 뜻하지 않으며,
실제 로봇을 움직이지 않는다. 최초 CUDA 커널 컴파일/모델 로딩은 오래 걸릴 수 있다.

기존 기록의 실행 조건 검사:

```bash
bash run.bash client examples/check.json
```

이 예제에서 `NOT_READY`는 예상 결과다. 오래된 관측, 닫힘/들기 충돌검사 누락,
그리퍼 설정을 실제 이유로 반환한다. 검사를 생략해 성공으로 표시하지 않는다.

표준 ROS CLI도 사용할 수 있다:

```bash
source /opt/ros/jazzy/setup.bash
source ~/capstone_release/robot_stack/grasp_skill/ros2_ws/install/setup.bash
ros2 action list -t
ros2 interface show navigation_skill_interfaces/action/Grasp
ros2 action send_goal /skills/grasp navigation_skill_interfaces/action/Grasp \
  "{operation: 'check', planning_frame: 'piper_base_link', plan_path: '~/capstone_release/robot_stack/grasp_skill/fixtures/historical_plan.json', stop_after: 'lift'}" \
  --feedback
```

## Action 계약

이름: `/skills/grasp`
타입: `navigation_skill_interfaces/action/Grasp`
상태: `/skills/grasp/health` (`std_srvs/srv/Trigger`)

| operation | 입력 | 작업 | 실제 장치 명령 |
|---|---|---|---|
| `generate` | object_path | GraspGenX 후보 생성 | 없음 |
| `plan` | object_path, scene_path, start_joints | 후보 생성 + 접근/파지/상승 경로 계획 | 없음 |
| `check` | plan_path, stop_after | 원본 물리 모델/실행 조건 검사 | 없음 |
| `execute` | plan_path, stop_after | 검사를 통과한 단계 실행 요청 | 명시적으로 활성화한 서버에서만 가능 |

공통 필드:

- `target_id`: 상위 작업 관리자의 대상 식별자. 기록에 보존한다.
- `planning_frame`: 반드시 `piper_base_link`.
- `fast`: 원본 TensorRT/native 경로 사용. 실패 시 다른 경로로 몰래 바꾸지 않는다.
- `confidence_threshold`: 후보 점수 기준, 기본 0.7.
- `stop_after`: `approach`, `grasp`, `lift`. 기본 `lift`.
- `max_age_s`: 원본 실행부의 관측 유효 시간, 기본 30초.

피드백은 `phase`, `message`, `elapsed_s`다. GPU 추론 내부 진행률을 임의로 만들지 않는다.
결과는 `success`, `code`, `message`, `output_dir`, `grasps_path`, `plan_path`,
`motion_commands_sent`, `completed_phase`, `report_json`이다.

- `GENERATED` / `PLANNED`: 오프라인 계산 성공. 실제 파지 성공을 뜻하지 않는다.
- `READY`: 실행 조건 검사 통과. 실제 동작은 하지 않았다.
- `NOT_READY`: 미충족 조건을 `readiness.reasons`에 반환.
- `COMPLETED`: 요청한 실행 단계 완료. 원본의 판정 범위를 확장하지 않는다.
- `CANCELED`, `TIMEOUT`, `FAILED`, `WORKER_FAILED`: 실패/취소 원인과 로그 확인.
- 실제 명령 여부가 확인되지 않은 비정상 실행은 `report_json.motion_state=unknown`으로 구분한다.

한 서버에서는 한 번에 한 요청만 처리한다. 처리 중 들어온 추가 목표는 거절한다.
잘못된 좌표계/경로/관절 배열, 비활성화 상태의 execute 요청도 수락 전에 거절한다.

## 디텍팅 skill과 연결할 때

첫 버전은 ROS 메시지에 대용량 배열을 넣는 대신 같은 로봇의 파일 경로를 전달한다.
입력 경로는 `~/capstone_release/robot_stack/` 아래의 실제 파일이어야 한다.

`object.npz`는 NumPy NPZ 형식이다 (`allow_pickle=False`):

- `points`: `(N,3)` 유한 XYZ, 최소 100점, 단위 m.
- `meta`: JSON 문자열. 원본의 `world_frame`, 촬영 시각, 관절값, 보정 해시 등 메타데이터를 유지한다.

`scene_path`는 원본 Mapper의 `map.npz` 형식이다:
`surface_points`, `esdf`, `grid_pose`, `grid_dims`, `voxel_m`, `world_frame`.
물체 점군과 장면 지도는 같은 PiPER 베이스 좌표여야 한다.
`start_joints`는 `joint1..joint6` 순서의 **모델 관절값 rad**다.
원본의 관계는 `q_model = q_encoder + joint_offsets_rad`이며 현재 오프셋은 복사된
`upstream/grasp_pipeline/calibration/physical_setup.json`에 있다.

중요한 좌표 구분: 원본 파일의 `world_frame='base_link'`는 PiPER 베이스를 뜻한다.
navigation SLAM의 `base_link`는 Scout의 바닥 투영 기준이다. 이름이 같다고 좌표가 같지 않다.
Action은 이를 `planning_frame='piper_base_link'`로 명시한다. 카메라/Scout/map 좌표를
그대로 넣으면 안 되며, 디텍팅/상위 어댑터에서 실제 보정된 변환으로 먼저 변환해야 한다.
이 래퍼는 임의의 TF나 단위행렬을 가정하지 않는다.

상위 관리자는 Python `rclpy.action.ActionClient(Grasp, '/skills/grasp')`로 호출한다.
`examples/*.json`과 `grasp_client`가 전체 필드와 피드백·결과 처리 예제다.

## 취소와 실행 범위

제공 클라이언트에서 Ctrl-C는 Action 취소를 요청하고 결과를 기다린다.
프로그램에서는 goal handle의 `cancel_goal_async()`를 호출한다.
계획/후보 생성은 별도 worker 프로세스를 중단한다. 실제 execute에서는 원본 실행기의
현재 자세 유지(finally/hold) 경로가 끝나기를 기다리고 취소 결과를 반환한다.
통신 장애 상태의 물리적 정지 또는 실제 로봇에서의 취소 성능을 검증한 것은 아니다.

현재 이 작업에서는 실제 execute를 실행하지 않았다. 원본 최신 설정은
`gripper_required=false`이며, 원본 계획기는 닫힘 sweep 및 물체를 부착한 lift 충돌
검사를 완료했다고 표시하지 않는다. 따라서 완전한 파지·들기 실행은 `NOT_READY`다.
현재 접근 테스트 기록을 완전한 파지 성공으로 바꾸거나 관련 검사를 우회하지 않았다.

필요 조건이 실제로 갖춰진 뒤 서버를 `bash run.bash server allow_motion:=true`로 시작하면
명시적인 `operation='execute'` 요청을 받을 수 있다. 서버 옵션은 시작 시 고정된다.
이 플래그만으로 원본 모델/피드백/관절 제한/관측 나이/충돌 검사 조건이 해제되지는 않는다.

## 결과와 검증 파일

각 요청은 `runs/goal-<UUID>/`에 request.json, worker.log, feedback.json,
result.json, action_result.json 및 candidates/plan/readiness 결과를 저장한다.
새 요청은 기존 결과를 덮어쓰지 않는다.

검증 기록은 `runs/` 아래에 있으며 원본 보존 검사는 `verify_snapshot.py`로 다시 실행할 수 있다.
원본 단위 테스트 27개와 래퍼 계약 테스트 8개, 실제 ROS Action 통신·취소·중복 거절을 검증했다.
실제 GPU 계획 결과와 최종 상태는 `VALIDATION.ko.md`를 참고한다.

이 설치는 systemd 자동 시작을 등록하지 않는다. 재부팅 후 `bash run.bash server`로 시작한다.
다른 팀 원본이나 SLAM을 변경하지 않고 이 서버만 종료할 수 있다.
