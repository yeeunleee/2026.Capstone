# brain: LLM 두뇌용 스킬 서버

로봇의 상위 동작을 MCP 도구로 열어서, LLM(Claude Code 또는 Claude API의 Fable)이 "무엇을 할지"를 정하게 한다.
"어떻게 움직일지"는 기존 스택이 맡는다. 모든 동작은 이 컴퓨터의 제어 센터 API를 거치므로
연결 확인, 정지 잠금, 다른 제어 중 차단, 주행 준비 같은 검사가 그대로 적용된다.
LLM은 정지는 걸 수 있지만 정지 잠금 해제는 할 수 없다. 해제는 사람이 운영 화면에서 한다.

## Scout 고정 상태에서 PiPER·RealSense만으로 분류·파지 시험

허브·Mac·Nav2·위치추정 없이 이 장비의 로그인된 Claude CLI로 전체 장면을 분류한다.
SAM3 `object`로 검출된 대상에 번호를 붙여 전체 이미지와 각 확대 이미지를 LLM에 전달한다.
쓰레기는 왼쪽, 분실물은 오른쪽, 판단 불가는 건너뛴다. LLM에는 도구를 주지 않으며 실행기는 검증된 분류만 받는다.
먼저 장면 전체의 분류를 끝내고 물체 ID별 분류·바구니를 고정한다. 현재 물체의 파지·투하·관측 자세 복귀 중에
원본 `LookaheadPlanner`가 다음 분류된 물체의 파지·경로를 별도 프로세스로 계획한다.
복귀 직후에는 백그라운드 계획이 진행 중이어도 새 RGB-D를 촬영한다. 다음 실행 전 새 촬영으로 대상·경로를 재검증한다.
복귀 후 방금 수거한 대상이 기존 위치에서 확인되면 그 대상으로 새 경로를 계산해 최초 시도에 더해 최대 두 번 재시도한다.
다음 물체의 준비된 경로는 재시도가 끝난 뒤 최신 깊이 장면으로 재검증한다.
두 번 재시도 후에도 같은 물체가 남으면 미수거로 기록하고 다른 대상을 처리한다.
확인된 물체의 분류는 재사용하며, 새 물체이거나
동일 표면임을 확인할 수 없을 때만 재검출·추가 분류한다. 잘못된 대상·바구니의 캐시는 사용하지 않는다.
이미 발견한 미처리 물체가 사라졌다는 이유만으로 전체 완료로 처리하지 않는다.

준비: Scout는 고정하고 PiPER는 저장된 관측 자세에 놓는다(`piper-arm park --move`).
`drop_left.json`, `drop_right.json`, `park_pose.json`이 필요하며 다른 프로그램이 같은 RealSense를 점유하고 있으면 종료한다.
현재 장비는 `claude auth status`의 로그인 상태와 이미지 입력·분류 응답까지 확인했다.

```bash
cd ~/capstone_release/robot_stack
sudo -v
# 전체 장면 분류 + 물체별 좌우 바구니 파지 계획. 팔 구동 없음.
bash brain/fixed_base_sort.bash --no-move
# 실제 파지 → 좌/우 투하 → 관측 자세 복귀 → 새 촬영을 반복
bash brain/fixed_base_sort.bash --move
```

기본 팔 속도는 `curobo-grasp pick-rgbd`와 같은 `default_pick_speed_scale()`로 읽는다.
`--speed-scale`로 배율을 지정할 수 있다. `--lookahead`는 기본 켜짐이며 `--no-lookahead`로 병렬 계획을 끌 수 있다.
상주 모델은 `curobo-grasp runtime-service start` 또는 cuRobo 프로젝트의 `bash tools/runtime_containers.sh up`으로 미리 로딩할 수 있다.
고정 베이스 정렬이 종료되면 현재 GPU 요청을 정리한 뒤 GraspGenX·SAM3·cuRobo 워커를 유지한다.
촬영 정지·파지 시작 자세·경로 추종·파지 도착·투하/복귀 시작 자세·투하/복귀 도착의 관절 허용오차는
원본과 고정 베이스 시험 모두 0.075 rad(약 4.30°)다. 촬영 정지 확인에는 0.5초 관측을 사용한다. 실패 시 0.5초 대기 후
새 RGB-D로 최대 3회 확인하고 계속 실패하면 종료한다. 실패한 촬영은 계획에 사용하지 않으며,
재촬영 기록은 각 `round-*/capture-check.json`, `fresh-*/capture-check.json`에 남긴다.
`--max-picks 1`로 수거 성공 개수를 한 개로 제한할 수 있다.
결과는 출력된 `grasp_pipeline/runs/fixed-sort-.../sort.json`에, 장면·대상 확대는 `round-000/scene.jpg`,
`round-000/target-*/target.jpg`에 저장된다. `--model` 생략 시 분류에 Opus (`claude-opus-5-5`)를 사용한다.
첫 관측의 물체별 Crop과 분류·수거 기록은 `robot_stack/object_memory/`에 JPEG·JSON 쌍으로 누적된다.
이 경로는 `--memory-dir`로 지정할 수 있다. 미리보기의 JSON에는 `run_mode: preview`가 기록된다.
`--intent "..."`로 이번 시험의 사람 명령을 전달할 수 있다. `--snapshot`은 구동 없는 저장 장면 검사에만 허용한다.
`--all --drop-bin left/right`와 달리 각 물체의 분류에 따라 바구니가 달라진다.
모든 대상이 바닥에 있다는 조건을 프롬프트에 명시하며, 바닥 위치는 쓰레기 판단 근거로 사용하지 않는다.
지갑·핸드크림·키링 인형은 보관할 분실물, 빈 병·종이컵은 쓰레기라는 예시로 용도·상태 기준을 설명한다.
알아볼 수 있는 개인 물건은 소유자를 모른다는 이유로 unknown 처리하지 않는다.
분류 기준은 `brain/classification_policy.py`에서 고정 베이스 시험과 미션 brain이 공유한다.
`sort.json`의 `classification_calls`, `classification_reuse_count`, `rounds[].picks[].lookahead`와
`lookahead_next`로 추론 횟수 및 병렬 계획 시작·재사용 여부를 확인할 수 있다.
`rounds[].picks[].lookahead_wait_s`에는 새 촬영 후 백그라운드 계획을 기다린 시간이 기록된다.
SAM3 검출 누락·판단 불가·도달 불가 대상은 결과에 남으므로 실제 장면의 모든 물체 처리를 보장하는 명령은 아니다.

## 도구

### 주행 중 Depth 물체 접근

`operator_mission.json`의 `depth_stop: true`에서는 `look_for_objects=true`로 출발하면 RGB-D 깊이로
바닥 물체를 반복 확인하고, 약 1m 앞에서 차체를 정지한다. 처음 확인한 거리가 1.3m 이내면 그 자리에서 정지한다.
`depth_fine_stop: true`에서는 카메라를 내린 뒤 같은 지도 위치의 후보를 세 프레임에서 확인하고, 최대 18cm씩
전진하며 재측정한다. 약 50cm 앞에서 `depth_stopped`로 끝난다. 대상이 사라지거나 구분되지 않으면 정지한다.
YOLO 토글은 탐지 RGB 비교 화면에 쓰인다. 다음 주행 전에는 팔을 주행 자세로 복귀시킨다.

### 물체 분류와 좌우 바구니 수거

`depth_stop: false`에서 YOLO를 쓰는 수거 미션은 `접근 → preparing_review → awaiting_decision → collecting → 팔 주행 자세 복귀`로 진행한다.
도착 즉시 자동 파지하지 않고, 정지한 상태에서 RGB-D를 촬영하고 SAM3로 접근한 대상 하나를 분리한다.
물체를 고정 목록으로 쓰레기/분실물에 대응시키지 않는다. 기존 brain이 사람 명령과 대상 이미지로 판단한다.

- `inspect_object(request_id)`: 고정된 전체 RGB·대상 확대 이미지와 `observation_id`를 받는다.
- `resolve_object(request_id, observation_id, category, reason)`: `trash`는 왼쪽, `lost_property`는 오른쪽,
  `unknown`은 건너뛰기다. 중복 응답은 한 번만 실행하며, 취소·만료·다른 관측의 응답은 거절한다.
- 허브는 물체 판단 요청을 발견하면 현재 LLM 턴 종료 후 같은 에이전트 세션에 이벤트를 전달한다.
  이미 `wait_for_task`로 따라가는 brain도 `pending_review` 또는 `robot_status`의 `mission.review`를 확인할 수 있다.
- (2026-12-09) 계획 모드(plan)는 폐지됨: 미션 파지 모드는 항상 execute이고 plan 요청도 execute로 처리된다. 아래는 이전 설명.
- 이전: 기본 `set_mission_grasp("plan")`은 분류 후 파지 계획·저장된 투하 목표 검사를 수행하고 `collection_preview`에서 정지한다.
  이는 수거 완료가 아니다. 실제 수거를 명령받으면 미션 시작 전에 `set_mission_grasp("execute")`를 사용한다.
  plan 결과 확인 후 execute로 바꾸려면 현재 미션을 취소하고 새로 시작해 새 관측을 사용한다.
- 실행은 **`~/capstone_release/grasp_pipeline` 원본**의 현재 프로필·보정·가중치 및 `drop-bin`을 사용한다.
  과거 `grasp_skill/upstream` 복사본의 자동 선택 파지로 분류 결과를 넘기지 않는다. 동일 snapshot과 해시로 묶인
  RGB 마스크를 원본 `pick_rgbd(target_mask=..., drop_bin=...)`에 전달한다. 기존 파지·투하 검사와 후퇴 방식은 유지한다.
- 원본의 `piper_realsense/config/drop_left.json`, `drop_right.json`이 필요하다. 기존 실행기가 바구니 도착과
  그리퍼 개방을 확인한 뒤에만 처리 완료로 기록하고 카메라/팔을 주행 자세로 복귀시킨다.
  실제 운반 중 실패·취소하면 기존 전체 정지 잠금을 적용해 다음 주행이 시작되지 않게 한다.
- 새 상태는 자동 건너뛰기·주행 정체 감시의 대상에서 제외한다. 판단 촬영 유효시간은 120초다.
  사용자 비상 정지, 센서 정지 확인, 원본 실행 검사는 계속 적용한다.

코드 갱신 뒤에는 관제 서버와 brain 스킬 서버·허브를 다시 시작하고, Mac의 `robot_brain`에도
`brain/mac/CLAUDE.md`와 `.claude/settings.json` 변경을 반영해야 한다. 이 업데이트 자체는 서비스를 재시작하거나 로봇을 구동하지 않는다.
가상 로봇의 기존 순찰은 그대로이며, 새 수거 흐름은 `control_center/tests/test_collection*.py`의 가짜 작업으로 검증한다.

로봇 없이 검사:

```bash
cd ~/capstone_release/robot_stack
/usr/bin/python3 -B -m pytest -q control_center/tests/test_collection.py control_center/tests/test_collection_worker.py
```

| 도구 | 하는 일 |
|---|---|
| `robot_status` | 위치, 위치 추정 여부, 지도 이름, 주행 준비, 미션·작업 진행, 연결, 정지 잠금, 탐지 |
| `list_places` / `save_place` / `remove_place` | 현재 지도의 장소 이름 관리. `save_place`는 지금 위치를 저장 |
| `set_detection` | 물체 탐지(YOLO-World) 켜기/끄기 |
| `go_to_place` | 장소로 이동(배달). `look_for_objects`면 가는 길의 쓰레기에 접근 |
| `patrol` | 여러 장소를 순서대로 반복 방문. `look_for_objects`면 순찰 + 청소 |
| `observe` | 관찰 패킷: 요약 + 지도(현재/마지막 위치) + 로봇 팔 자세 그림 + 최근 카메라 사진(1초 간격 6장) |
| `turn` | 제자리 회전 5~180° (Nav2 Spin) |
| `move_forward` | 앞으로 0.05~1.0 m, 0.1 m/s (Nav2 DriveOnHeading) |
| `face` | 장소나 본 물체 쪽으로 회전 |
| `step_to` | 로봇 기준 앞/왼쪽 0.3~2.0 m 지점으로 경로 계획 이동 |
| `arm_status` | 현재 팔 자세(팔 미연결이면 저장된 기본 자세): 관절, 손끝 위치, 카메라 방향, 간이 검사, 옆·위 그림 |
| `arm_preview_pose` | 이름 붙은 자세 미리보기: `drive`(=`default`, 저장된 주행 자세), `look_down`(PiPER에 저장된 관측 자세) |
| `arm_preview_reach` | 손끝을 (앞, 왼쪽, 바닥 위 높이)에 두는 간이 IK 미리보기. 닿지 않으면 남는 거리를 알림 |
| `arm_plan_check` | 기존 cuRobo 오프라인 계획(IK + 충돌 + 궤적)으로 정밀 검사. 팔 연결 필요, GPU 사용 |
| `wait_for_task` | 진행 중인 작업의 새 이벤트나 종료까지 기다렸다가 반환 |
| `cancel_task` | 작업과 주행 미션 취소(정지 잠금 없음) |
| `emergency_stop` | 전체 정지 + 정지 잠금 |

장소는 `places.json`에 지도 ID별로 저장된다.

회전·직진(`turn`, `move_forward`, `face`)은 제어 센터가 미세 접근에 쓰는 Nav2 동작 서버(`/nav2_baseline/spin`,
`/nav2_baseline/drive_on_heading`)를 직접 부른다. 보내기 전에 제어 센터 상태로 같은 조건(설정 전용 모드 아님,
정지 잠금 없음, 수동 조종·미션·다른 주행 없음, Scout 연결, 주행 준비)을 확인하고, 속도 명령은 주행 게이트를 거친다.
Nav2 도착 판정이 위치만 보므로(`PositionGoalChecker`) 제자리 회전은 목표 지점 이동으로 할 수 없다.

팔 도구는 모두 미리보기이며 팔을 움직이지 않는다. 간이 미리보기(`arm_preview.py`)는 조립 모델의 순운동학으로
관절 한계, 바닥과의 거리(5 cm), Scout 차체 상자와의 거리(3 cm)만 본다(메시 충돌·바구니·궤적 없음).
`look_down` 미리보기와 관제 이동은 모두 `piper-arm park --move`가 기본으로 읽는 `piper_realsense/config/park_pose.json`의 6개 관절값을 사용한다.
팔 실행은 기존 팔 경로의 미해결 항목(MoveIt 계획 서버, 궤적 컨트롤러 등)이 풀린 뒤에 붙인다.

## 실행

```bash
brain/run.bash --dry-run      # 이동은 흉내만, 상태·장소는 실제
brain/run.bash                # 실제 동작
```

ZeroTier 주소 `http://127.0.0.1:8765/mcp`에서 열리고, 요청마다 `Authorization: Bearer <brain/.token>`이 필요하다.
토큰은 처음 실행할 때 만들어지며 git에 들어가지 않는다.

Claude Code에서 붙이기 (Mac):

```bash
claude mcp add --transport http robot http://127.0.0.1:8765/mcp --header "Authorization: Bearer $(ssh yelee@127.0.0.1 cat capstone_ws/robot_stack/brain/.token)"
```

## 제스처

`gestures.py`에 정해진 팔 동작만 정의한다. LLM은 관절 각도를 만들지 않고 이름(과 `point`의 방향)만 고른다.

| 제스처 | 길이 | 내용 |
|---|---|---|
| `wave` | 8.0 s | 팔을 세워 손을 약 0.87 m로 올리고(카메라는 정면) 좌우 ±12°로 두 번 흔든 뒤 돌아옴 |
| `nod` | 3.4 s | 손목(카메라)을 두 번 숙임 |
| `shake` | 3.4 s | 팔 전체를 기본 방향 기준 ±15°로 좌우 |
| `point` | 6.3 s | `direction_deg`(로봇 정면 0, 왼쪽 +, -60~60) 방향으로 팔을 뻗었다가 돌아옴 |

규칙: 기본(주행) 자세에서 시작·종료, 키프레임 사이는 코사인 가감속 보간(0.05 s 간격), 모든 샘플에서
관절 한계·바닥 5 cm·차체 상자 3 cm, 관절 속도 45°/s 이하, 8.5 s 이내. `gesture_preview`가 전 구간을 검사한다.
기본 자세의 joint1이 -3.9°라서 좌우 흔들기는 기본 방향 기준 상대값(`"yaw"`)으로 정의한다.

### 실행 설계 (아직 연결 안 됨)

실행은 기존 팔 경로의 미해결 항목(궤적 컨트롤러, 계획 서버 등)이 풀린 뒤 붙인다. 그때 지킬 조건:

- 실행 전: 차체 정지·다른 조종 없음, 정지 잠금 없음, 미션 없음, 팔 연결·정지, 기본 자세에서 3° 이내
  (아니면 기존 기본 자세 복귀를 먼저), 처음에는 운영 화면의 "실행 허용"을 사람이 켠 동안만,
  팔이 휩쓰는 범위(팔 기준 약 0.8 m) 안에 깊이 점·사람이 없을 것.
- 실행: 검증한 샘플 궤적을 그대로 보낸다(처음에는 속도 0.6배). 관절 추종 오차 5° 초과 시 정지.
  `emergency_stop`과 운영 화면의 전체 정지는 팔 궤적을 즉시 취소한다.
- 실행 후: 기본 자세 복귀를 확인한다.
- 나중에 두뇌 모드에서 제스처만 허용 목록으로 풀 수 있다(손끝 목표 이동은 계속 사람 확인).

## 순찰(patrol) 동작

- 장소마다 제어 센터 미션(`mission-start`) 하나를 보낸다. 끝난 단계가 `point_reached`면 도착, 그 밖은 실패로 기록하고 다음 장소로 간다.
- **설 자리 보정**: 설 수 있는지는 Nav2가 쓰는 지도(`/map_nav`, 노이즈 점 제거 — `nav2_baseline/map_speckle.py` 공유)로 판단하고,
  서는 칸 자체는 원래 `/map`에서도 비어 있어야 한다(제어 센터가 원래 지도로 목표를 검사). 장소가 벽에 붙어 로봇(반경 0.32 m)이 설 수 없으면, 1 m 안에서 가장 가까운 설 수 있는 통로 지점으로 옮겨
  표시 위치를 바라보고 선다(이벤트로 알림). 1 m 안에 자리가 없으면 시작 전에 거절한다.
- **물체 앞 대기 후 계속**: 제어 센터는 물체를 확정하면 `handoff_ready`(또는 `object_review`/`object_lost`)에서 파지 팀을 무기한 기다린다.
  잡기가 아직 없으므로 5초(검토 4초, 놓침 2초) 머문 뒤 `mission-resume`으로 그 물체를 건너뛰고 원래 장소로 계속한다.
  머무는 동안 카메라가 물체를 내려다보므로 사람이 보기에도 "찾았다"가 드러난다.
- **같은 물체 반복 방지**: 제어 센터는 미션 시작마다(= 구간마다) 건너뛴 물체 목록을 비운다. 그래서 순찰 작업이 처리한 물체의 위치를
  기억해 두고, 0.6 m 안에서 같은 종류를 다시 만나면 바로 계속한다(접근 자체는 제어 센터가 하므로 막지 못함).
- **멈춤 감시**: Nav2 progress checker(0.1 m/15 s)와 복구와 별도로, 45초 동안 위치·방향 변화가 없으면 그 구간을 취소하고 다음으로 간다.
- 끝나면 `결과: N구간 중 M곳 도착, 처리한 물체 K개 · 실패: …` 이벤트와 `results`/`handled`를 준다.
- **위치 불확실 대응**: `robot_status`/`observe`의 `localization`(confirmed / estimated / lost, 마지막 지도 일치 후 시간)을 보고한다.
  - 주행 중 15초 넘게 지도와 일치하지 않으면(drive_gate는 30초에 정지) 미션을 잠깐 멈추고, 가장 가까운 키프레임이 기록된
    방향으로 돌아 10초까지 지도 일치를 기다린 뒤 같은 목표로 다시 간다(구간당 최대 2번). 지도 위 위치의 92~98%는 어떤 방향으론
    재위치 인식이 되지만, (위치, 방향) 쌍으로는 20~28%만 되기 때문에 "기록된 방향을 보기"가 효과가 크다(가상 측정).
  - 이미 위치를 잃었으면(움직일 수 없음) 멈춰서 45초까지 기다리고, 찾으면 그 구간을 한 번 다시 간다. 못 찾으면 사람에게 요청하고 작업을 멈춘다.

## 자체 시험 (로봇·제어 센터 없이)

```bash
.venv/bin/python -B selftest.py     # 제스처 6종 검증, 팔 자세·IK, 노이즈 필터 규칙, 실제 지도 필터, 설 자리, 순찰 도우미, 가상 주행 168회
```

로봇 모델(팔 조립, 차체 배치, 관절 한계, 기본 자세)은 `fixtures/robot_model.json`에서 읽는다(갱신: `--refresh-fixture http://127.0.0.1:8090`).
저장소 전체 검사(`diagnostics/run_offline_checks.sh`)에 포함되어 있다.

## 가상 로봇으로 시험하기 (로봇 없이)

`sim/virtual_robot.py`는 스킬 서버가 쓰는 제어 센터 API를 흉내 내는 가상 로봇이다(127.0.0.1:8090).
저장 지도(기본 "4층 복도 v3")의 점유 격자를 Nav2처럼 노이즈 점을 지운 뒤(반경 0.32 m 팽창) A*로 경로를 계획하고, 실제 위치에서 보이는 가장 먼 경로점을
4번/초 다시 골라 따라간다(pure pursuit 흉내, 좁은 틈에서 경로를 벗어나도 다시 찾음). Nav2와 같은 progress checker
(0.1 m 또는 0.15 rad / 15 s)로 막히면 미션을 `failed`로 끝낸다. 회전·직진은 벽 앞에서 멈춘다(주행 게이트 흉내).
가상 쓰레기(bottle, can, cup)는 탐지가 켜져 있을 때 시야(3.5 m, ±35°)에 들어오면 접근 → `handoff_ready`에서 실제처럼
`mission-resume`을 기다리고, 건너뛴 물체 목록은 미션마다 비운다(실제 제어 센터와 같음). 카메라는 가상 위치에서 가장 가까운 실제 키프레임 사진을 준다(그 방향 기록이 없으면 가장 가까운 장면으로 대체).

**위치·주행기록 오차 모델** (`--noise off|realistic|harsh`, `--seed N`, 실행 중 `POST /sim/noise {"profile": ..., "seed": ...}`):
로봇은 실제 위치(물리, 벽, 카메라, 물체 발견)와 추정 위치(제어 센터가 보고하고 내비가 따라가는 값)를 따로 가진다.
주행기록(바퀴+시각)은 실행마다 고정된 거리·회전 배율 오차, 회전 드리프트, 걸음마다 잡음을 갖고, 시각 주행기록은 가끔(주로 빠른 회전 중)
추적을 잃어 그동안 드리프트가 커진다. 재위치 인식은 카메라가 실제로 기록된 키프레임 장면을 볼 때만(가까운 위치·비슷한 방향) 추정을
바로잡고, 드물게 복도의 비슷한 곳으로 잘못 맞춘다. drive_gate처럼 지도 일치 없이 30초 넘게 움직이면 위치를 잃은 것으로 보고 멈춘다.
벽 충돌은 실제 위치로 판단하되, 실제 Nav2의 지역 지도처럼 벽을 보고 옆으로 비켜 간다. `GET /sim/world`는 실제 위치(`pose`)와
추정(`estimate`), 오차 상태(`noise`)를 준다. 시험용: `POST /sim/kidnap {"dx", "dy", "dyaw_deg", "lost"}`. 기본은 `off`(기존과 동일).
팔은 저장된 기본 자세로 연결된 것처럼 보고하고, 정밀 경로 계산(cuRobo)은 쓸 수 없다.

```bash
.venv/bin/python sim/virtual_robot.py      # 가상 로봇 (실제 제어 센터에서 로봇 모델만 한 번 읽어 옴)
./run.bash --sim                           # 스킬 서버를 가상 로봇에 연결 (장소는 places.sim.json)
curl -X POST http://127.0.0.1:8090/sim/reset_stop -d '{}'   # 시험용: 가상 정지 잠금 해제
```

## 웹 페이지 로그인

관제(:8768), 장소 편집(:8766), 시뮬레이션 보기(:8767)는 운영 화면과 같은 접속 코드(`control_center/.access-code`)로 로그인합니다.
한 번 로그인하면 세 페이지 모두 12시간 열립니다(`brain_session` 쿠키, 운영 화면의 `session` 쿠키와 별개).
맥 에이전트 같은 프로그램은 계속 `brain/.token`을 씁니다 (`webauth.py`).

## 장소 편집 페이지

`places_editor.py`(+ `places_editor.html`)는 장소 파일을 사람이 고치는 웹 페이지다. 제어 센터와 별개로 8766 포트에서 연다.

```bash
.venv/bin/python places_editor.py           # http://127.0.0.1:8766 (운영 화면 접속 코드로 로그인)
```

지도 전체 위에 장소를 표시하고, 지도 클릭으로 추가, 끌기로 위치 이동, 화살표 끝 점으로 방향 조정, 목록에서 이름·설명·좌표 수정과 삭제를 한다.
실제(`places.json`)와 가상(`places.sim.json`) 파일을 고를 수 있고, 로봇의 현재 위치(가상) 또는 마지막 확인 위치(실제)를 빨간 화살표로 보여 준다.
벽·미관측 칸에 놓인 장소는 ⚠로 표시하고, 벽에 너무 붙은 장소는 로봇이 실제로 설 통로 지점을 점선 원으로 보여 준다. 저장하면 이전 파일을 `.bak`으로 남기고, 스킬 서버는 다음 호출부터 바로 반영한다.
