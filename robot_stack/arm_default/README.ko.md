# Default 자세 복귀 경로 준비

이 디렉터리는 저장된 default 관절각으로 복귀하는 **cuRobo 관절 공간 경로 계획**을 제공한다.
로봇 연결, CAN/ROS 명령 송신, 모터 enable, 그리퍼 제어는 하지 않는다.
웹 대시보드의 기존 MoveIt 복귀 버튼과는 독립된 명령이다. 서비스를 재시작하거나
자동 실행을 등록하지 않았다. 현재 산출물은 실제 이동 준비가 끝났다는 뜻이 아니다.

## 재사용한 내용

- `grasp_pipeline/src/capstone_curobo/{planning,physical,frames}.py`: 수정 없는 복사본.
  planner 구성, 충돌 모델 검증, 궤적 직렬화, 속도 제한 retiming을 그대로 사용한다.
- `grasp_pipeline/models/physical`: PiPER, 80 mm 그리퍼, D435와 마운트 충돌 모델.
- `grasp_pipeline/calibration/physical_setup.json`: 관절 보정값.
- `rgbd_capture`: 모델 mesh, hand-eye와 모델의 출처 확인에 필요한 기록.
- `robot_stack/control_center/default_pose.json`: 기존에 실제 CAN 피드백으로 저장한 default.

`sources.lock.json`에 복사한 파일의 원래 경로, SHA-256, 수정 시각을 기록했다.
`upstream/models`에는 원본 모델 기록을 보관하고, `models`에는 경로를 navigation
복사본으로 변경한 모델을 둔다. 모델의 형상과 검증값을 새로 승인하지 않았다.
Python/CUDA 라이브러리만 기존 `grasp_pipeline/.venv`에서 읽는다. bytecode 생성을
금지하고 GPU/임시 캐시를 이 디렉터리 `.cache`로 지정한다. pip 설치는 하지 않았다.

## 저장된 default와 좌표 규칙

관절 순서: `joint1, joint2, joint3, joint4, joint5, joint6`.

엔코더 각도(도): `[-3.893, 8.999, -47.068, -5.127, 42.091, -2.528]`.
저장 시각: `2026-11-10T22:29:44+0900`. 현재 물리 자세를 다시 읽은 값이 아니다.

팀 규칙:

```text
q_model = radians(q_encoder_deg) + offsets_rad
offsets_rad = [0, 0, 0.09983, 0, 0, -0.03473]
q_encoder = q_model - offsets_rad
```

시작/목표 양쪽에 이 보정을 한 번씩 적용한다. 출력에는 모델 관절 궤적과 엔코더
관절 궤적을 구분해 저장한다. 손끝 위치에 대한 IK 대신 `plan_cspace()`를 사용해
저장된 여섯 관절각 자체를 목표로 한다. 최종 오차는 각 관절 0.003 rad 이내로 검사한다.

## 움직이지 않고 실행

```bash
cd ~/capstone_release/robot_stack/arm_default
bash run.bash status
bash run.bash test
bash run.bash plan --demo
```

`--demo`는 default에서 J1만 +5도 바꾼 **가상의 정지 시작 상태**다.
카메라/팔/Scout에 연결하지 않는다. 실제 cuRobo GPU 계산은 수행한다.
출력은 기본적으로 `runs/default-<시각>.json`이며 기존 파일을 덮어쓰지 않는다.

사용자가 제공한 시작 상태로 계획하려면 다음 형식의 JSON 파일을 준비한다.

```json
{
  "joint_names": ["joint1", "joint2", "joint3", "joint4", "joint5", "joint6"],
  "joint_space": "encoder",
  "joints_deg": [1.107, 8.999, -47.068, -5.127, 42.091, -2.528],
  "stationary": true,
  "synthetic": true,
  "source": "example only; replace with explicitly recorded encoder feedback"
}
```

```bash
bash run.bash plan --start examples/start.json
```

파일 입력은 오프라인 기록일 뿐, 파일에 `synthetic=false`를 적더라도 실기 동작이
허용되지 않는다. 이 프로그램은 `--move`/`--execute` 옵션을 제공하지 않는다.

## 출력과 후속 연결

- `phases.return_default`: 파지 팀과 같은 `joint_names`, `position`, `dt_s`,
  `time_s`와 가능한 미분값을 가지는 **모델 좌표** 궤적.
- `encoder_trajectory`: 오프셋을 뺀 실제 엔코더 좌표의 `position_rad`와 `time_s`.
- `preview_only=true`, `execution_authorized=false`, `motion_commands_sent=false`.
- 관절 한계, 시작/목표 일치, 연속 샘플 간 최대 0.02 rad, 샘플 속도 0.1 rad/s 검사.

`return_default`는 파지 팀의 `approach/grasp/lift`와 다른 단계다. 출력 파일을 기존
`execute-plan --move`에 바로 넣는 인터페이스가 아니다. 후속 이동 제어기는 현재 피드백,
정지 상태, 계획 유효성, 그리퍼/물체 상태를 다시 검사한 뒤 엔코더 궤적을 사용해야 한다.

선택적으로 `--scene scene.json`을 주면 `base_link` 기준 cuboid를 최대 15개 추가한다.
형식은 `{"frame":"base_link","cuboids":[{"name":"obstacle","dims":[0.1,0.1,0.1],
"pose":[1,0,0,1,0,0,0]}]}` 이다. 위치는 m, quaternion은 wxyz이다.
이 예시 좌표는 실제 장애물 측정값이 아니다.

## 실제 이동 전에 남은 사항

복사한 팀 모델에는 바닥 z=-0.24 m와 손목 카메라/그리퍼가 들어 있지만, Scout 차체·트레이
양옆 턱·현재 주변 장애물·잡고 있는 물체의 전체 충돌 검증은 없다. 특히 기존
`tray_geometry.json` 실측값은 null이다. 팀의 과거 고정 베이스 실험 승인을 모바일
장착 환경의 검증으로 간주하지 않는다. 실제 손목/영점 보정이 변경되었다면 이 snapshot도
갱신해야 한다.

후속 단계는 실측 장착/충돌 모델과 최신 센서 상태를 반영한 계획, Scout 정지 확인,
파지 팀 제어 API에 대한 복귀 실행·취소·정지·도착 확인 연결이다. 이번 단계에서는
실기 실행 경로를 열지 않는다.
