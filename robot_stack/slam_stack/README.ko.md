# RGB-D SLAM / 위치 추정 준비

실행 위치: `~/capstone_release/robot_stack/slam_stack`.
다른 팀 폴더를 수정하지 않고 navigation의 승인된 기구 모델·hand-eye·default 자세를 사용한다.

## 구성

D435 RGB + aligned depth + CameraInfo → default 자세 입력 검사 → RTAB-Map → /map → Nav2 costmap / planner.
Scout CAN 속도 피드백 → 수신 전용 wheel_odometry.py → /odom 및 odom→base_link TF → RTAB-Map.
TF: map → odom → base_link → camera_link → camera_color_optical_frame.
base_link는 Scout CAD의 XY 원점을 바닥에 투영한 좌표다. 승인된 모델로 계산한 PiPER 베이스는 이 좌표에서 (0.053003, 0.005, 0.255980)m다.
카메라 TF는 현재 관절 FK와 기존 hand-eye로 계산한다. 카메라 내부 optical TF는 RealSense 드라이버가 제공한다.

팔 피드백이 0.7초 이상 지연되거나, 팔이 움직이거나, 저장된 default에서 어느 관절이든 0.5도 이상 벗어나면 RGB-D 전달을 중단한다. 복귀 후 입력이 재개된다. 장시간 중단·위치 변경 후에는 재위치 추정 확인이 필요하다. 이것은 주행 중지 장치가 아니라 SLAM 입력 검사다.

## 사용

```bash
cd ~/capstone_release/robot_stack/slam_stack
bash run.bash preflight
# 카메라가 이미 켜져 있으면 중복 실행하지 않는다.
bash run.bash camera
# 별도 터미널: 지도 생성 / 위치 추정. 실제 주행 명령을 보내지 않는다.
bash run.bash mapping
# 지도 생성 종료(Ctrl-C) 후 기존 DB로 위치 추정
bash run.bash localization
```

기본 DB는 `maps/rtabmap.db`. 종료 시 저장하며 기존 지도를 자동 삭제하지 않는다.
다른 지도는 `database:=~/capstone_release/robot_stack/slam_stack/maps/NAME.db`로 지정한다.
처음 실제 복도를 움직이며 관측하기 전에는 복도 지도가 없다. 정지 상태 테스트만으로 주행 중 위치 추정 정확도를 판단할 수 없다.

기본 Nav2는 planner/smoother만 실행한다. `full_nav2:=true`는 전체 서버를 추가하지만 속도 출력은 `/navigation_preview/cmd_vel`에만 연결된다. 실제 `/cmd_vel` 또는 Scout CAN으로 전달하는 연결은 없다. 실제 주행을 위해서는 별도 명시적 통합·검증이 필요하다. 이 폴더의 스크립트는 Scout 드라이버를 시작하지 않는다.

현재 기본 odometry는 auto이며 실제 카메라에서는 Scout CAN 수신 전용 wheel 모드, synthetic에서는 visual 모드를 선택한다. wheel_odometry.py는 USB 일련번호로 Scout 어댑터를 찾으며 CAN 프레임을 송신하지 않는다. Scout V2 0x221의 실제 차체 속도 피드백을 적분한다. raw encoder tick 직접 적분이나 IMU 융합은 아니다. 수신 단절 시 유효한 TF/odom 발행을 중단하고 상태를 오류로 유지하므로 CAN 확인 후 새 지도 세션을 시작해야 한다. 명시적으로 visual을 쓰려면 odometry:=visual을 전달한다. 외부 Scout 드라이버의 `/odom` 및 odom→base_link TF를 사용할 때는 `odometry:=wheel wheel_can:=false`로 실행한다. visual 모드와 wheel TF 발행자를 동시에 사용하지 않는다. wheel 좌표 원점·축이 위 base_link 정의와 일치하는지도 확인해야 한다. D435는 D435i와 달리 IMU가 없어 이 구성은 IMU를 요구하지 않는다.

Nav2 차체 footprint는 CAD 차체/타이어 바깥에 3cm를 더한 보수적 사각형이다. 팔 전체의 3D 충돌 검사나 기존 default 복귀 경로 검사를 대체하지 않는다. 바스켓의 기존 1cm 안전폭은 팔 충돌 검사 쪽 설정이며 이 폴더에서는 변경하지 않는다. 손목 카메라만으로 차체 사방의 모든 장애물을 관측할 수 없으므로 무인 연속 주행 검증은 별도다.

## 상태 및 검증

- `/navigation/input_status`: 입력 허용/차단 사유, 전달 프레임 수.
- `/odom`: Scout wheel odometry (기본).
- `/navigation/wheel_odom_status`: CAN 수신, freshness, 누적 이동거리, 오류 상태.
- `/navigation/visual_odom`: 명시적 visual 모드의 RGB-D odometry.
- `/navigation/depth_cloud`: 장애물 점군.
- `/map`: RTAB-Map occupancy grid.
- `/navigation_preview/global_costmap/costmap`: Nav2 전역 비용 지도.
- `runs/preflight.json`, `runs/live-report.json`: 실제 센서 수신/팔 자세 검사.
- `runs/smoke-report.json`, `runs/localization-report.json`: 가상 입력 통합 검사.

`bash run.bash smoke`는 ROS_DOMAIN_ID=91에서 가상 RGB-D만 사용한다. 실제 CAN/카메라를 열지 않으며 테스트 DB는 `maps/smoke-*.db`에 저장한다. 테스트 지도를 실제 운용 지도 대신 사용하면 안 된다.

실제 카메라 드라이버는 `runs/camera.log`, 시험 로그는 `runs/` 아래에 있다. 자동 시작 서비스는 설치하지 않았다. 재부팅 후에는 위 명령으로 시작한다.

## 2026-11-13 wheel 연결 검증

기존 지도 DB를 보존하고 별도 Scout wheel odom 검증 지도를 생성했다. 시작 스크립트 run.bash와 웹 지도 생성은 기본 auto 설정을 공유한다. TF map→odom은 RTAB-Map, odom→base_link는 wheel_odometry.py, base_link→camera_link는 input_guard.py가 발행한다. 초기 pose/twist covariance는 보수적인 경험값으로, 바퀴 슬립과 실제 이동거리 보정은 별도 실측이 필요하다. 검증 로그: runs/wheel-live-validation.json. 롤백: odometry:=visual 또는 runs/before-wheel-* 백업의 launch 복원. 기존 지도에 새 odom 원점을 임의로 이어 쓰지 않는다.
