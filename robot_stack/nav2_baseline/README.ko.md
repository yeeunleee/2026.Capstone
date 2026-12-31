# Nav2 기본 파이프라인 (Scout / RGB-D)

웹 없이 실행하는 연구 baseline. 설치된 Nav2 1.3.13의 `nav2_bringup/launch/navigation_launch.py`를 직접 include한다. upstream launch/BT/C++는 수정하지 않는다.

## 웹 디버깅 클라이언트

기존 관제실의 **Nav2 디버깅 열기** 또는 `http://127.0.0.1:8080/nav2/`에서 동일한 파이프라인을 관측·실행한다. 기존 접속 코드를 사용한다.

- 저장 지도 선택 → 파이프라인 시작/중단 (`manage.py`가 독립 systemd unit 관리).
- 위치 재인식, 혼합 odometry, lifecycle 서버 10개의 상태와 시작 실패 이유 표시.
- 지도 클릭 또는 map 좌표·도착 방향 입력 → 표준 ComputePathToPose → 경로 표시.
- 30초 안의 경로 ID로 표준 NavigateToPose 요청 및 취소·결과 확인. CAN 피드백과 주행 입력이 준비된 경우 **실제 차체가 주행**한다.
- 웹을 닫거나 관제실 서버가 재시작돼도 독립 파이프라인은 계속 실행된다. 웹 자체가 주행 알고리즘을 실행하지 않는다.
- 현재 위치가 확정되지 않거나 센서가 오래되면 경로/action 버튼을 비활성화한다. 동일한 상태를 headless 출력 게이트에서도 계속 감시한다.

UI 어댑터는 `control_center/nav_view.py`, 기본 pipeline 관리자는 `nav2_baseline/manage.py`이며 표준 ROS action은 계속 CLI/상위 태스크에서 직접 사용할 수 있다.

## 재사용하는 기본 기능

- NavFn (기본 Dijkstra), MPPI (DiffDrive), 기본 NavigateToPose / NavigateThroughPoses BT.
- 기본 progress/goal checker, 재계획 및 recovery, costmap layers, smoother server.
- velocity smoother → collision monitor → 최종 속도 출력.
- 공식 launch의 lifecycle manager, route server, docking server, waypoint follower도 그대로 실행한다. 단일 point goal에서는 route/docking을 호출하지 않는다.
- 기본 BT는 smoother 서버가 존재한다고 자동으로 경로 smoothing을 호출하지 않는다. 기본 트리의 실행 순서를 그대로 유지한다.

## Scout에 맞춘 설정

`build_config.py`가 설치 당시 upstream YAML에서 `config/scout.yaml`을 생성한다. 변경 목록은 `config/changes.json`, 원본은 `upstream/`에 있다.

- 입력: `/map_nav` (RTAB-Map `/map`에서 노이즈 점 제거, 아래 참고), `/odom` (기존 혼합 추정), `/tf`, `/tf_static`, `/navigation/depth_cloud`.
- **지도 노이즈 필터** (`map_filter.py`, `map_speckle.py`): `navigation.launch.py`가 Nav2와 함께 띄운다. `/map`을 받아 바닥 한가운데 떠 있는
  작은 장애물 점(8-연결 10칸 이하, 주변 2칸의 80% 이상이 빈 바닥)을 빈칸으로 바꿔 `/map_nav`로 낸다. 벽에 붙은 것과 미관측(-1)은 건드리지 않는다.
  Nav2 static layer는 실시간 관측으로 지워지지 않아 이런 점이 경로 계획에서 벽(+0.7 m 팽창)으로 남기 때문이다.
  지운 칸에 실제로 작은 물체가 있으면 global/local costmap의 depth 층이 보이는 대로 다시 표시한다.
  제어 센터(화면 표시, 목표 검사)는 원래 `/map`을 그대로 쓴다. 끄기: `map_filter:=false` (지도를 그대로 전달). 결과: `/map_nav/info`.
- base_link, 실제 차체 footprint + 2 cm padding; LaserScan 입력 대신 D435 PointCloud2.
- 최대 전진 0.1 m/s, 각속도 0.2 rad/s. MPPI 전진 추종. 기본 BT는 유지하되 출력 게이트가 후진 및 한도 초과 recovery 명령을 정지·취소한다. 후방 센서 없이 후진을 활성화하지 않는다.
- MPPI footprint collision scoring, unknown 경로 금지, 저속에 맞는 progress checker.
- Collision Monitor의 기본 Approach 정책: 충돌까지 시간이 짧으면 감속, footprint 안 충돌은 정지. depth가 0.5초 이상 오래되면 정지.
- 기존 RTAB-Map/hybrid 알고리즘은 유지한다. localization 시 저장 원본을 checksum 검증하고 `.sessions` 복사본을 사용한다.
- 시작 전 중복 파이프라인과 정지 피드백을 확인하고 CAN 모드로 전환한다. RC 유실(4)만 있으면 제조사 상태 초기화 프레임을 한 번 보내며, 정상 상태·CAN 모드·오류 0을 실제로 확인해야 시작한다. 비상정지·다른 오류·RC 제어 중에는 초기화하지 않는다. 초기화 중 속도는 항상 0이다.

## 실행

Thor: `~/capstone_release/robot_stack/nav2_baseline`

```bash
cd ~/capstone_release/robot_stack/nav2_baseline
bash run.bash localization --list
# 별도 SLAM이 실행 중이면 그 소유 실행기에서 먼저 정상 중단한다.
# 카메라, 팔 default 상태, 바퀴 피드백은 기존 센서 환경을 사용한다.
bash run.bash localization map-20261113-163248-7c55ab521f6a
```

별도 터미널에서 상태 확인:

```bash
bash run.bash status
source ../scout/activate.bash
ros2 action list -t
```

이미 위치 추정이 실행 중이라면 `bash run.bash navigation`만 실행한다. 기존 preview Nav2는 namespace가 다르지만 불필요한 GPU/CPU 사용을 줄이려면 SLAM을 `nav2:=false`로 실행하는 편이 좋다. 동일 baseline은 중복 실행하지 않는다.

저장 지도 사용은 `localization` 진입점을 사용한다. 지도 생성은 기존 `slam_stack/run.bash mapping`으로 계속 할 수 있다. 이 headless 세션은 웹 map-control의 시작/중단 목록에 등록되지 않는다. 실행 터미널 Ctrl-C 또는 실행한 systemd unit으로 관리하며 웹에서 별도 SLAM을 동시에 시작하지 않는다.

## 표준 ROS 인터페이스

- 경로 계산: `/nav2_baseline/compute_path_to_pose` (`nav2_msgs/action/ComputePathToPose`).
- 목표 주행: `/nav2_baseline/navigate_to_pose` (`nav2_msgs/action/NavigateToPose`). 좌표는 `map` 기준.
- 경로: `/nav2_baseline/plan`; costmap: `/nav2_baseline/{global,local}_costmap/costmap`.
- 제어: `cmd_vel_nav` → `cmd_vel_smoothed` → `/nav2_baseline/cmd_vel` (모두 baseline namespace).
- 웹/CLI/상위 태스크는 같은 ROS action을 호출한다. 웹 연결이 실행 수명을 결정하지 않는다.

실제 주행을 요청하는 예시 (준비 상태를 확인하고 좌표를 실제 지도에서 검증한 목표로 바꾼다):

```bash
ros2 action send_goal /nav2_baseline/navigate_to_pose nav2_msgs/action/NavigateToPose \
  '{pose: {header: {frame_id: map}, pose: {position: {x: 1.0, y: 0.0}, orientation: {w: 1.0}}}}' --feedback
```

## 현재 실행 범위

`localization` 실행은 공식 Scout ROS2 드라이버와 `drive_gate.py`를 포함한다.

`Nav2 Collision Monitor → /nav2_baseline/cmd_vel → drive_gate → /scout_driver/cmd_vel → Scout SDK → CAN`

- 차체 CAN은 USB serial `REPLACE_WITH_DEVICE_SERIAL`로 찾는다. 팔 어댑터를 사용하지 않는다.
- 공식 드라이버 odom과 TF는 `/scout_driver/odom`, `/scout_driver/tf`로 분리한다. 기존 hybrid `/odom`과 글로벌 TF 소유권을 유지한다.
- 시작만 하면 정지 상태를 유지한다. 활성 NavigateToPose 목표와 신선한 정상 입력이 모두 있어야 최대 0.1 m/s, 0.2 rad/s를 전달한다.
- CAN 상태 0.6초(실측 200ms 주기), 속도 피드백 0.25초, Nav2 속도 명령 0.25초, depth 0.5초 등의 기한을 감시한다. 오류나 입력 단절 시 0을 발행하고 현재 목표를 취소·정지 상태로 고정한다. 새 목표 없이 자동 재출발하지 않는다.
- 저장 지도 재인식을 한 번 확인한 뒤 연속 odometry가 유효하면 정지 중에는 위치 확인을 유지한다. 재인식 없이 실제로 이동한 시간은 30초로 제한한다. 신선도 부족은 즉시 출력을 차단한다. 실제 차체 오류나 wheel integrator의 연속성 오류(wheel_valid=false)는 위치 확인을 무효화한다. 콜백이 잠시 지연됐다가 적분 연속성이 유지된 채 복구된 경우에는 마지막 지도 재인식을 보존한다. 이는 정밀 위치 오차의 통계적 보장은 아니다.
- `/navigation/base_control_status`가 연결·준비·차체 상태·차단 사유를 제공한다. `/navigation/base_stop` (`std_srvs/Trigger`)은 즉시 0을 발행하고 현재 목표를 정지시킨다. 웹은 이 계약을 사용하는 클라이언트다.
- 관제실의 팔 동작 검사에 활성 Nav2 목표를 포함한다. 웹 종료로 주행 서비스가 종료되지는 않는다.
- `bash run.bash navigation` 단독 실행에는 물리 드라이버가 없다. 격리 fixture는 계속 이 진입점을 사용한다.

실제 복도 목표 도착·반복 재위치추정·사각지대 주행 성능은 별도 실물 시험이 필요하다. 이번 연결 검증에서는 물리 이동 목표를 보내지 않았고 CAN 속도 명령 0과 실제 피드백의 정지 판정을 확인했다.

CAN-only 초기화 근거: [AgileX Scout Mini 설명서](https://agilexrobotics.gitbook.io/scout-mini/3.-getting-started), 표 3.5 제어 모드 및 표 3.6 상태 초기화. 현재 SDK `ResetRobotState()`는 빈 구현이므로, 문서의 `0x441` / DLC 1 / `00` 프레임을 제한된 시작 절차에서만 사용한다. 실행 중 자동 오류 초기화는 하지 않는다.

## 검증

`bash run.bash verify`는 ROS_DOMAIN_ID=92에서 가상 map/odom/depth/차체만 사용한다. 실제 CAN과 카메라를 열지 않는다. 공식 Nav2 전체 lifecycle 활성화, ComputePathToPose, NavigateToPose 폐루프 도착, action 취소, 충돌·sensor timeout 정지와 속도 한도를 검사한다. 결과: `verification/pipeline.json` 및 `nav2-smoke.log`. 이 결과는 실제 복도 재위치추정/실물 주행 정확도 검증을 대신하지 않는다.

실험 모듈 교체 시 `/map`, `/odom`, `map→odom→base_link`와 센서 프레임 계약을 유지하면 Nav2는 그대로 사용할 수 있다. SelaVPR/CricaVPR는 현재 설치하거나 활성화하지 않았다.
