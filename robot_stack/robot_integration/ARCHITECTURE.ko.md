# ROS 2 통합 설계와 현재 구현 범위

## 원칙

ROS 2 토픽(연속 관측), 서비스(짧은 설정/조회), Action(오래 걸리는 작업)을 사용한다.
Nav2의 표준 BT는 경로 재계획·주행 recovery를 그대로 담당한다. 상위 mission coordinator는
간단한 상태 머신으로 순서를 관리한다. 현재는 통합 supervisor와 설정만 구현했으며,
전체 mission 실행기는 설계 단계다. 구현되지 않은 API가 실제로 연결됐다고 취급하지 않는다.

```mermaid
flowchart TD
    Sensors[기존 카메라 / Scout 피드백] --> SLAM[기존 SLAM / Localization]
    Sensors --> Perception[YOLO-World + yolo_ros RGB-D]
    Perception --> Observations[vision_msgs Detection3DArray]
    SLAM --> TF[map → odom → base_link → camera]
    TF --> Observations
    Observations --> Mission[Mission coordinator: 다음 구현]
    Mission --> Nav2[Nav2 NavigateToPose Action]
    Nav2 --> Control[속도 중재 / interlock: 연결 전]
    Mission --> Handoff[대상 위치 힌트 / 팀 자체 재탐지: 연결 전]
    Handoff --> Grasp[Grasp Action / GraspGenX / cuRobo]
```

## 현재 연결한 부분

- `detection_skill`: 4.7.1 upstream, Thor 전용 독립 Python 환경, YOLO-World small,
  입력 기본 5Hz, RGB/정렬 depth/CameraInfo 동기화. 세그멘테이션 모델 불필요.
- `/perception/yolo/*`: 내부 구현 메시지. 다른 모듈은 이에 직접 의존하지 않는다.
- `/perception/objects_camera`, `/perception/objects`: 표준 `vision_msgs/msg/Detection3DArray`.
  후자는 **관측 시각**의 TF가 있을 때만 map으로 변환한다. 관측 시각은 원본 유지.
  0.75초보다 오래된 관측은 폐기한다. 관측이 없다는 빈 배열도 정상 데이터다.
- 추적 ID는 실행 세션 접두사를 붙인다. ByteTrack ID는 같은 시야 내 추적용이며,
  장시간 가려진 물체를 다시 알아보는 영구 ID가 아니다. 영구 대상 저장소는 다음 구현이다.
- `/perception/input/enable` (`std_srvs/SetBool`): 파지 중 탐지 일시 정지 가능.
- `/integration/health` (`std_srvs/Trigger`), `/diagnostics`: 센서 freshness와 Action 서버,
  정지 상태 및 아직 연결되지 않은 항목을 표시한다. `success`는 관측/서버 가용성이고,
  `ready_for_autonomous_mission`은 아직 항상 false다. health는 구동 허가가 아니다.
- `bringup.launch.py`: 모듈별 실행기 조합. 기존 카메라/SLAM은 시작하지 않는다.
  perception 기본 true, Nav2/grasp 기본 false. 기존 서버와 중복 기동하지 않는다.

## 상위 작업 순서: 다음 구현

1. `WAIT_READY`: localization 품질, 카메라·depth·odom freshness, 팔 주행 자세,
   단일 제어권, 대상 프레임 변환을 확인한다. TF 존재만으로 localization 성공 판정 금지.
2. `SELECT_TARGET`: 연속 관측으로 바닥 물체를 확인하고 map 기준 대상 ID를 고정한다.
   YOLO 종류는 쓰레기/분실물의 소유권 판단이 아니다. 현재 출력은 **일반 물체 관측**이다.
3. `PLAN_APPROACH`: 바닥 검증, 차체 footprint, costmap, 팔 작업 범위를 반영한 후보 자세 생성.
   `ComputePathToPose`로 도달성을 확인한다. 단순히 물체 좌표로 주행하지 않는다.
4. `NAVIGATE`: `/nav2_baseline/navigate_to_pose` Action. 상위 취소는 활성 하위 Action에
   전달하고 취소/정지 완료를 확인한다. timeout, 대상 소실, localization 이상은 정지로 전이.
5. `STOP_AND_REDETECT`: odom으로 실제 정지 확인 후 주행 명령권 해제. grasping 팀에
   대상 힌트 전달, 팀 자체 디텍팅으로 대상 재확인. 우리 마스크나 점군은 필수 입력이 아니다.
6. `GRASP`: grasping 팀 관측을 기존 `/skills/grasp`의 입력 artifact로 변환하는 어댑터가
   필요하다. 현재 Action의 `target_id`는 이름표일 뿐, 자체 탐지를 자동 실행하지 않는다.
7. `VERIFY`: 그리퍼 피드백/팀 자체 관측으로 파지 성공 확인. 경로 실행 완료만으로 성공 금지.
8. `RETURN_READY`: 팔 복귀와 대상 완료 기록. 작업별 deadline, 최대 재시도, 오류 코드를 기록.

## 좌표와 데이터 계약

- `map`: 장기 목표 위치, `odom`: 연속 국소 움직임, `base_link`: Scout 기준.
- `piper_base_link`: 팔 기준. 다른 팀 파일의 `base_link` 명칭과 혼동하지 않는다.
  실제 장착 외부 보정이 없으면 임의 정적 TF를 만들지 않는다.
- RGB에 정렬된 depth와 그에 맞는 CameraInfo를 사용한다. raw depth를 직접 대입하지 않는다.
- 현재 3D 박스는 보이는 표면의 통계 추정치다. 바닥 제거, 정확한 완전 물체 크기,
  충돌 모델, 검증된 팔 접근 자세를 의미하지 않는다.
- pose covariance의 위치 대각은 임시 보수값 0.01 m², 회전은 미관측 큰 값이다.
  실제 센서 오차/SLAM 불확실성을 학습·측정한 값이 아니다.
- grasp handoff 제안: `target_id`, `class_name`, `PoseStamped`(map), 관측 시각/허용 오차.
  팀 자체 detector가 이를 받아 동일 대상인지 확인하는 계약을 확정해야 한다.

## 제어권과 장애 처리

- 센서/TF는 기존 노드가 소유한다. 새 모듈이 `/odom`, `map→odom`, 카메라를 중복 발행하지 않는다.
- 통합 supervisor는 `/cmd_vel` 발행이나 CAN 송신을 하지 않는다. Nav2 이후의 실제 구동 연결은
  기존 제어 스택이 소유한다. 작업 중 `/navigation/nav2_can_gate`와 Scout driver가 활성화된 것도
  관측했으므로, 구동이 물리적으로 연결되지 않았다고 가정하면 안 된다. 통합 설정의
  `hardware_velocity_verified_by_integration: false`는 연결 부재가 아니라 이 통합 작업에서
  제어권·interlock을 검증하지 않았다는 뜻이다.
- 팔이 작업 중이면 차체 명령 차단, 차체 이동 중이면 팔 실행 차단. software interlock과
  물리 emergency stop은 역할이 다르다. 현재 이 interlock은 미구현으로 readiness에 표시된다.
- ML 노드는 best-effort 최신 영상, 작은 큐, 제한된 입력 빈도로 운용한다. 제어/odom은 별도 노드.
- Nav2 기본 recovery가 팔 상태와 센서 사각에 적합한지 물리 연결 전 결정한다.

## 실행

로봇에서 기존 카메라/SLAM/grasp가 떠 있으면:

```bash
cd ~/capstone_release/robot_stack/robot_integration
bash run.bash bringup
```

탐지도 이미 떠 있으면 `bash run.bash monitor` 또는
`bash run.bash bringup start_perception:=false`로 상태 감시만 실행한다.
백그라운드 상태 감시는 `bash service.bash start`, 중지는 `bash service.bash stop`을 사용한다.
Nav2를 새로 시작할 때만 `start_navigation:=true`, grasp가 없을 때만 `start_grasp:=true`.
`bash run.bash health`로 준비되지 않은 항목을 확인한다.

## 실물 검증 순서

1. 카메라 정렬·단위·TF 확인, 여러 거리에서 물체 3D 위치 오차 측정.
2. SLAM과 탐지를 같이 켜고 지연 p95 및 odom 주기 비교.
3. 바닥 검증과 대상 유지, 접근 자세 도달성 검증. 경로 계산까지만 수행.
4. 차체/팔 interlock 및 취소 시험 후 저속 실주행.
5. 팀 자체 재탐지 연결, 그리퍼 닫힘/잡은 물체 충돌 검증, 정지 상태 파지.
6. 개별 단계 성공 후 mission coordinator를 연결해 전체 순서를 시험한다.
