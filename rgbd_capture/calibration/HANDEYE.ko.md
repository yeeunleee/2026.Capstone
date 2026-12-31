# 손목 D435 hand–eye 보정: AgileX ROS 패키지

처음부터 따라 하려면 **[단계별 실행 안내](STEP_BY_STEP.ko.md)**를 사용한다.
이번 작업의 출력물은 [Original ArUco ID 582·80mm PDF](aruco-original-582-80mm.pdf)다.
실제 크기/100%로 출력하고 흰 여백을 제외한 검정 사각형 변 길이를 실측한다.

실측 보정 도구는 사용자가 선택한
[`agilexrobotics/handeye_calibration_ros`](https://github.com/agilexrobotics/handeye_calibration_ros)다.
손목 D435 구성에서는 **`mode:=eye_in_hand`**를 사용한다.
카메라는 PiPER에 고정하고 ArUco 마커는 베이스에 대해 움직이지 않는 작업대에 고정한다.
RGB–Depth 내부 보정과 그리퍼 TCP 보정은 별도다.

## 현재 준비 상태 (2026-11-05)

- 호스트: Ubuntu 24.04 / ROS 2 Jazzy. upstream 선택 브랜치는 `humble`이다.
- `../../calibration_ros_ws/src/handeye_calibration_ros`에 upstream 소스 snapshot을 준비했다.
  셸의 GitHub DNS 조회가 되지 않아 GitHub connector로 받았으며 git checkout은 아니다.
  파일별 upstream blob SHA는 `../../calibration_ros_ws/UPSTREAM.json`에 기록했다.
  upstream의 `__pycache__`는 제외하고 소스 내용은 유지했다.
- Jazzy에서 `colcon build --symlink-install --packages-select handeye_calibration_ros`와
  `rclpy`, `cv2`, `scipy`, `tf_transformations`, 보정 노드 모듈 import가 통과했다.
- 사용자가 `realsense2_camera`, `aruco_ros`를 설치했다. PiPER 공식 ROS `humble`
  소스의 `piper`, `piper_msgs`도 별도 ROS 환경에 추가해 빌드했다.
  공통 환경은 `source ~/capstone_release/calibration_ros_ws/activate.sh`로 활성화한다.
- PiPER ROS를 `auto_enable:=false`로 실행하여 실제 `/end_pose`, `/end_pose_stamped`,
  `/joint_states_single` 수신을 확인했다. ArUco 노드는 ID 582·0.08m로 시작했다.
  사용자가 `diagnostic_updater`를 4.2.7로 업데이트한 뒤 ROS 카메라도 정상 실행됐다.
  D435 RGB8 640×480·30fps와 color CameraInfo 수신을 확인했다.
- 사용자가 마커 검출을 확인하고 20자세를 수집하여
  `ros_results/2026-11-05_15-38-15_calibration.json`을 저장했다.
  이를 `handeye.json`으로 가져왔으며 `verified=false`다.
  서로 다른 정지 자세 두 개의 고정 마커 위치가 20.744mm·1.676° 차이 났다.
  기록은 같은 접두사의 `_validation.json`에 있다. 이 값만으로 원인을 특정하지 않는다.
- 현재 `http://localhost:8765`는 아래 전체 장면 시각화다.
  ROS 카메라·PiPER·ArUco·구독 미리보기는 종료하고 native RGB-D와 CAN 피드백을 사용한다.
- 앞선 장치 점검에서 D435 `REPLACE_WITH_DEVICE_SERIAL`의 RGB-D와 PiPER `S-V1.8-2` 펌웨어 응답을
  확인했다. 당시 `can4`에서 주기 관절 피드백은 없었고 실제 보정 관측 쌍도 없었다.
- 후속 Follower 설정과 사용자 본체 전원 재시작 후, `can4`의 실제 관절 피드백이
  약 200Hz로 복구됐다. 상태 정상·오류 코드 0, 여섯 관절 모터와 그리퍼 enable은 false다.
  `runs/post-power-cycle-20261105-150449-655351/result.json`에 수신 결과를 기록했다.

## 전체 장면으로 먼저 확인하기

ROS 카메라·PiPER·ArUco·`preview_ros.py`를 종료하고 실행한다.
이미 화면이 실행 중이면 중복 실행하지 않고 새로고침한다.

```bash
source ~/capstone_release/rgbd_capture/activate.sh
cd ~/capstone_release/rgbd_capture
fixed-grasp view --inspect-handeye --hz 3 --port 8765
```

[시각화 화면](http://localhost:8765)에 실제 RGB·Depth, 관절 피드백 기반 로봇,
베이스 좌표계의 점군과 마커가 표시된다. VS Code 원격 접속은 8765 포트를 전달한다.

1. 마커와 카메라 장착을 고정하고 마커 네 모서리가 보이게 한다.
2. 팔을 멈추고 **현재 마커를 기준으로 고정**을 누른다. 첫 정지 관측은 자동 기준으로도 사용된다.
3. 팔을 수동으로 움직여 앞뒤·좌우 기울기와 위치가 다른 자세를 만든다.
4. 각 자세에서 1~2초 멈춰 노란 현재 마커가 청록색 점선 기준에 유지되는지 확인한다.
   아래 이동 mm·회전 °와 빨간 이동 표시도 함께 본다.
5. **마커 확대**로 두 윤곽을 비교하고 **전체 보기**로 로봇·주변 점군을 살펴본다.
   드래그는 회전, Shift+드래그는 이동, 휠은 확대다.

보라색 선은 RGB 카메라 시야다. 오른쪽 원본 점군과 가운데 베이스 좌표 점군은
같은 입력에 서로 다른 좌표계를 적용한 것이다.
기준 재설정은 화면의 비교 기준만 바꾸며 보정 행렬을 수정하지 않는다.
마커 영상 재투영 오차(px)는 hand-eye 정확도 자체를 뜻하지 않는다.
표시의 5mm·1° 초과 강조는 한 기준과의 순간 차이이며 독립 검증 RMS 판정과 다르다.
한 자세에서 겹쳐 보이는 것만으로 정확도를 확인할 수 없으므로 여러 정지 자세에서 비교한다.
이 모드는 미검증 결과 표시를 명시적으로 허용하지만 계획 생성과 검증 상태 변경은 제공하지 않는다.

## 1. ROS 환경과 드라이버

ROS 노드는 `rgbd_capture` 가상환경과 별도 터미널에서 실행한다.
단계별 안내에서 ROS 전용 `.ros-venv`를 만들었다면 각 ROS 터미널에 그 환경을 활성화한다.
현재 준비한 보정 패키지만 다시 빌드하려면 다음을 사용한다.

```bash
source /opt/ros/jazzy/setup.bash
cd ~/capstone_release/calibration_ros_ws
colcon build --symlink-install --packages-select handeye_calibration_ros
source install/setup.bash
```

이후 각 ROS 터미널에서도 ROS와 이 overlay의 `setup.bash`를 source한다.
Humble 장비에서는 해당 장비의 ROS 설치 경로를 사용한다.
위 빌드 성공만으로 주변 드라이버의 Jazzy 호환성이 검증된 것은 아니다.
새 환경에는 OpenCV, SciPy, ROS의 tf-transformations가 필요하다.

카메라 노드는 RealSense color image와 그 영상에 대응하는 CameraInfo를 발행해야 한다.
기존 `wrist-preview`, `fixed-grasp view` 등 같은 D435를 여는 프로그램은 먼저 종료한다.
PiPER는 [공식 ROS 드라이버](https://github.com/agilexrobotics/piper_ros/tree/humble)를 준비하고,
실제 CAN 인터페이스와 teaching 상태·정상 피드백을 확인한다.
공식 드라이버의 시작 예시는 다음과 같다. `can4`는 실제 장치명에 맞춘다.

```bash
ros2 launch piper start_single_piper.launch.py can_port:=can4 auto_enable:=false
```

`auto_enable:=false`는 노드 시작 시 자동 enable을 끄는 설정이다.
현재 팔 상태를 disable로 바꾸거나 teaching 상태로 전환하는 명령은 아니다.
팔 자세는 수동으로 바꾸고 데이터 수집 중에는 멈춘다.

## 2. ArUco 마커와 토픽·프레임

upstream은 **Original ArUco dictionary** 마커를 사용한다.
기존 `board-9x6-25mm.pdf`는 체커보드이므로 이 ArUco 수집용 마커와 다르다.
출력한 마커를 평평하게 고정하고, 검정 마커 정사각형의 실제 변 길이를 m로 측정한다.
ID와 크기는 실제 출력물에 맞춘다.

먼저 실행 중인 드라이버에서 실제 이름을 확인한다.

```bash
ros2 topic list -t
# 아래 이름은 예시. 드라이버의 실제 토픽으로 바꾼다.
ros2 topic type /end_pose
ros2 topic echo /end_pose --once
ros2 topic echo /camera/camera/color/camera_info --once
```

| 입력 | 타입 | 의미 |
| --- | --- | --- |
| `piper_topic` | `geometry_msgs/msg/Pose` | 로봇 끝단 ee → 베이스, 위치 m·자세 quaternion |
| `marker_topic` | `geometry_msgs/msg/PoseStamped` | 마커 → 카메라 cam |

upstream 기본 `piper_topic`은 `/piper_ctrl_node/end_pose`지만 현재 PiPER ROS 소스는
`end_pose`에 Pose, `end_pose_stamped`에 PoseStamped를 발행한다.
실제 토픽 이름과 타입을 확인하여 **Pose 토픽**을 지정한다.

[aruco_ros](https://github.com/pal-robotics/aruco_ros/tree/humble-devel)의 기본 launch는
stereo 카메라 이름을 사용하므로 RealSense 이름으로 바꿔야 한다.
다음은 raw color 영상, ID 582, 한 변 80mm인 경우의 노드 실행 예시다.
영상·CameraInfo 토픽, optical frame, ID와 크기를 실제 값으로 바꾼다.

```bash
ros2 run aruco_ros single --ros-args \
  -p marker_id:=582 -p marker_size:=0.08 \
  -p camera_frame:=camera_color_optical_frame \
  -p reference_frame:=camera_color_optical_frame \
  -p marker_frame:=handeye_marker -p image_is_rectified:=false \
  -r /image:=/camera/camera/color/image_raw \
  -r /camera_info:=/camera/camera/color/camera_info

# 다른 ROS 터미널에서 확인
ros2 topic echo /aruco_single/pose --once
```

rectified 영상을 쓰면 해당 영상·CameraInfo와 `image_is_rectified:=true`를 함께 사용한다.
마커 pose의 `header.frame_id`는 color optical이어야 한다.
`reference_frame`을 base나 camera_link로 설정하면 출력 좌표계가 달라진다.

## 3. 정지 자세별 수집과 계산

토픽이 실제로 수신되는 상태에서 보정 노드를 시작한다.
아래 `piper_topic`은 앞 단계에서 확인한 실제 Pose 토픽이다.

```bash
cd ~/capstone_release/calibration_ros_ws
ros2 run handeye_calibration_ros handeye_calibration --ros-args \
  -p mode:=eye_in_hand -p min_num:=15 \
  -p piper_topic:=/end_pose -p marker_topic:=/aruco_single/pose \
  -p result_save_path:=~/capstone_release/rgbd_capture/calibration/ros_results
```

- `Enter`: 한 쌍 수집. 마커와 팔 pose를 차례로 읽으므로 둘 다 수신될 때까지 팔을 정지한다.
- `d`: 마지막 샘플 삭제.
- 지정한 최소 수집 수 이후 `q`: 계산·저장 후 종료.
- `c`: 계산하지 않고 종료.

마커를 고정한 채 15~20개 정도의 서로 다른 자세를 수집한다.
평행 이동뿐 아니라 적어도 두 독립 회전축에 대해 각도를 바꾸고, 마커가 잘리지 않게 한다.
보정 노드는 시간 동기화된 관측 쌍이나 정지 상태를 자동 검증하지 않는다.
결과는 `ros_results/<시각>_calibration.json`에 저장된다.

## 4. 파지 코드로 가져오기

결과 JSON의 `position`은 m, `orientation`은 **[x,y,z,w]**다.
부가 `rpy` 대신 quaternion을 사용한다. JSON에 mode·카메라 시리얼·프레임 정보는 없으므로
실제로 사용한 모드와 장치를 직접 지정한다.
다음 명령은 별도 Python 터미널에서 실행한다. 결과 경로는 실제 파일로 바꾼다.

```bash
source ~/capstone_release/rgbd_capture/activate.sh
cd ~/capstone_release/rgbd_capture
fixed-grasp handeye-import calibration/ros_results/<시각>_calibration.json \
  --mode eye_in_hand --camera-serial REPLACE_WITH_DEVICE_SERIAL
```

이 명령은 `calibration/handeye.json`을 저장한다. `eye_in_hand` 결과는 카메라 → 끝단
변환이며 역행렬을 취하지 않는다. `eye_to_hand` 결과를 여기에 사용하지 않는다.

이 프로젝트는 `T_A_B`를 B 좌표 → A 좌표로 정의한다.
E는 `model.fk(q)`의 끝단, C는 D435 color optical이다.
ROS의 끝단 ee와 카메라 cam이 각각 E·C와 같은 경우 변환을 그대로 가져온다.
프레임이 다르면 실측한 다음 두 행렬을 담은 JSON을 `--frame-transforms <파일>`로 지정한다.

```text
T_E_ee: ROS 끝단 ee → 로컬 모델 끝단 E
T_cam_C: D435 color optical C → ROS 마커 pose 기준 cam
T_E_C = T_E_ee × T_ee_cam(ROS 결과) × T_cam_C
```

JSON 키는 `T_E_ee`, `T_cam_C`이며 값은 각각 m 단위의 4×4 강체 변환이다.
ROS end_pose가 TCP 기준이고 로컬 E가 플랜지이면 TCP 오프셋을 먼저 확인한다.
카메라 housing의 camera_link와 color optical도 동일한 프레임으로 가정하지 않는다.

## 5. 독립 검증

가져오기만 하면 `verified=false`로 저장한다. upstream 결과에는 관측 쌍이나
검증 오차가 저장되지 않으므로 파일 형식 변환만으로 파지용 검증을 통과시키지 않는다.
ROS 계산에 사용하지 않은 자세에서 고정 보드를 다시 관측하여 검증한다.
검증용 보드는 ArUco와 별개의 체커보드여도 된다.

현재 제공되는 독립 검증 수집기는 체커보드를 사용한다.
ROS 카메라·PiPER 노드를 종료한 뒤 기존 SDK 환경을 사용하는 수집기를 실행한다.
검증 보드는 이 수집 과정 내내 고정한다. 다음 규격은 기존 출력용 체커보드 예시다.

```bash
fixed-grasp handeye-sample --columns 9 --rows 6 --square-m 0.025 \
  --samples calibration/validation_samples.json
```

다른 자세에서 위 명령을 반복해 최소 12개를 수집한다. 적어도 두 회전축에 변화가 필요하다.
기존 `board-9x6-25mm.pdf`는 100%/실제 크기로 출력하고 한 칸 크기를 실측한다.
보드 검사 이미지에서 0번 코너가 같은 물리적 코너인지 확인한다.
수집기는 보드 검출·재투영 오차·실제 관절 피드백·정지 상태를 확인한다.

```bash
fixed-grasp handeye-import calibration/ros_results/<시각>_calibration.json \
  --mode eye_in_hand --camera-serial REPLACE_WITH_DEVICE_SERIAL \
  --validation-samples calibration/validation_samples.json
```

프레임 변환을 사용했다면 검증할 때도 같은 `--frame-transforms`를 지정한다.
가져온 `T_E_C`를 고정하고 각 관측의 `T_B_E × T_E_C × T_C_board`가 일정한지 검사한다.
위치 RMS 5mm·회전 RMS 1° 기본 기준을 통과하면 `verified=true`가 된다.
행렬을 재추정하지 않으며, 검증 실패 시 결과를 저장하고 종료 코드 1을 반환한다.
합성 관측을 사용한 결과는 synthetic으로 유지되어 실제 실행에 사용할 수 없다.

다른 수집기로 기록할 때도 검증 파일은 같은 보드에 대한 JSON 목록이어야 한다.
각 원소는 `camera_serial`, `camera_frame: "color_optical"`, `model_sha256`,
`T_B_E`, `T_C_board`, `reprojection_px`와 가능하면 `board` 규격·`synthetic`을 담는다.
로봇 모델 해시는 `fixed-grasp doctor`로 확인한다.
fitting에 쓴 관측을 재사용하면 독립 검증이 되지 않는다.
작업 영역의 별도 기준점에서도 실제 오차를 확인하고 TCP 보정을 별도로 수행한다.

기존 `board-add`, `board-print`, `handeye-fit`은 오프라인 도구로 유지한다.
선택한 ROS 보정 결과를 적용하는 과정에서는 `handeye-fit`을 호출하지 않는다.
