# PiPER + 손목 D435 hand–eye 따라하기

Ubuntu 24.04 / ROS 2 Jazzy, D435 `REPLACE_WITH_DEVICE_SERIAL` 기준이다.
보정은 `agilexrobotics/handeye_calibration_ros`의 `eye_in_hand`로 수행한다.
현재 보정 패키지·PiPER ROS 빌드와 실제 ROS 카메라·팔 pose 수신까지 확인했다.
실행 중인 노드가 있으면 아래 시작 명령을 중복 실행하지 않는다.
각 단계의 확인 기준을 통과한 뒤 다음 단계로 넘어간다.

## 1. 마커 출력

이번 절차에서 사용할 규격은 다음과 같다.

| 항목 | 값 |
| --- | --- |
| Dictionary | Original ArUco (`DICT_ARUCO_ORIGINAL`) |
| ID | 582 |
| 검정 마커 정사각형 한 변 | 80mm |
| ROS `marker_size` | 실측값이 80mm일 때 `0.08`m |

[출력용 A4 PDF](aruco-original-582-80mm.pdf)를 **실제 크기/100%**로 출력한다.
페이지 맞춤·축소를 끈다. 흰 여백을 제외하고 검정 사각형 바깥쪽부터 반대쪽 바깥쪽까지 잰다.
가로·세로가 각각 80mm인지 확인한다. 다르게 출력됐다면 실제 길이를 m로 환산해 사용한다.
가로·세로 배율이 다르면 다시 출력한다.

흰 여백을 남겨 평평하고 단단한 판에 붙인다. 카메라는 손목에, 마커는 작업대에 고정한다.
마커는 보정 수집이 끝날 때까지 같은 위치에 둔다.

**확인 기준:** ID 582 마커 준비, 실측한 한 변 길이 기록.

이 ID·80mm는 이번 작업에서 정한 값이다.
[upstream README](https://github.com/agilexrobotics/handeye_calibration_ros)는 Original ArUco를
사용하며 실제 마커의 ID·크기에 맞춰 설정하라고 안내하고, 특정 ID·출력 크기를 고정하지 않는다.

## 2. 필요한 ROS 드라이버 설치

새 터미널에서 실행한다. `rgbd_capture`나 `piper_realsense` 가상환경은 사용하지 않는다.
이 단계의 ROS 전용 가상환경은 기존 두 환경과 별개다.

```bash
source /opt/ros/jazzy/setup.bash
sudo apt update
sudo apt install ros-jazzy-realsense2-camera ros-jazzy-aruco-ros \
  ros-jazzy-tf-transformations ros-jazzy-rqt-image-view \
  python3-venv python3-pip python3-scipy python3-opencv

cd ~/capstone_release/calibration_ros_ws
python3 -m venv --system-site-packages .ros-venv
touch .ros-venv/COLCON_IGNORE
source .ros-venv/bin/activate
python -m pip install piper_sdk==0.6.2
git clone --depth 1 --branch humble \
  https://github.com/agilexrobotics/piper_ros.git src/piper_ros
python /usr/bin/colcon build --symlink-install \
  --packages-select piper_msgs piper handeye_calibration_ros
source install/setup.bash
```

`src/piper_ros`가 이미 있다면 clone을 반복하지 않고 해당 소스를 확인한다.
공식 PiPER 소스는 Humble용이므로 Jazzy에서 위 빌드가 성공하는지 확인해야 한다.
이 작업에는 MoveIt·시뮬레이터 패키지를 빌드하지 않는다.

```bash
ros2 pkg prefix piper
ros2 pkg prefix realsense2_camera
ros2 pkg prefix aruco_ros
ros2 pkg prefix handeye_calibration_ros
python -c 'import piper_sdk, rclpy, cv2, scipy, tf_transformations; print("imports OK")'
```

**확인 기준:** 네 패키지 경로가 출력되고 `imports OK`가 나온다.
설치·clone·빌드가 실패하면 오류를 해결한 뒤 진행한다.

## 3. ROS 터미널 준비

카메라·팔·마커 인식·보정 노드는 동시에 실행해야 한다.
새 ROS 터미널을 열 때마다 준비된 공통 환경을 활성화한다.

```bash
source ~/capstone_release/calibration_ros_ws/activate.sh
```

| 터미널 | 실행할 것 |
| --- | --- |
| A | D435 카메라 |
| B | PiPER 피드백 노드 |
| C | ArUco 인식 |
| D | 보정 수집 |
| E | 영상 표시·토픽 확인 |

기존 `wrist-preview`, `fixed-grasp view` 등 D435를 여는 프로그램과
기존 PiPER 키보드 조작·SDK 프로세스는 종료해 장치 사용이 겹치지 않게 한다.

## 4. D435 영상 확인 — 터미널 A

```bash
ros2 launch realsense2_camera rs_launch.py \
  serial_no:=_REPLACE_WITH_DEVICE_SERIAL \
  camera_namespace:=camera camera_name:=camera \
  enable_color:=true enable_depth:=false \
  enable_infra1:=false enable_infra2:=false \
  rgb_camera.color_profile:=640x480x30 \
  color_qos:=DEFAULT color_info_qos:=DEFAULT
```

시리얼 앞 `_`는 RealSense ROS의 문자열 지정 방식이다.
보정의 마커 검출에는 RGB만 사용한다.

터미널 E에서 공통 환경을 source한 다음 실행한다.

```bash
ros2 topic echo /camera/camera/color/camera_info --once
ros2 run rqt_image_view rqt_image_view
```

영상 선택 메뉴에서 `/camera/camera/color/image_raw`를 고른다.
CameraInfo의 `header.frame_id`를 기록한다. 아래 단계는 `camera_color_optical_frame`을 가정한다.
다른 이름이면 터미널 C의 두 frame 값을 그 이름으로 바꾼다.

**확인 기준:** 실제 영상에 마커 전체와 흰 여백이 선명하게 보이고 CameraInfo가 수신된다.

`diagnostic_updater::Updater` undefined symbol 오류가 나면 이 호스트에서 확인된
4.2.6→4.2.7 ABI 불일치인지 확인하고 다음 패키지를 업데이트한다.

```bash
sudo apt-get install --only-upgrade ros-jazzy-diagnostic-updater
```

## 5. PiPER 실제 피드백 확인 — 터미널 B

```bash
ip -details link show can4
```

기존 어댑터의 실제 인터페이스가 `can4`인지, 링크가 UP이고 bitrate가 1000000인지 확인한다.
다른 인터페이스라면 USB-CAN 어댑터를 식별한 뒤 아래 `can4`를 실제 이름으로 바꾼다.

PiPER의 지원되는 teaching 방식으로 수동 자세 변경이 가능한 상태를 준비한다.
그다음 피드백 노드를 실행한다.

```bash
ros2 launch piper start_single_piper.launch.py \
  can_port:=can4 auto_enable:=false
```

터미널 E에서 확인한다.

```bash
ros2 topic type /end_pose
ros2 topic echo /end_pose --once
ros2 topic echo /joint_states_single --once
ros2 topic echo /end_pose_stamped --field header.stamp
```

마지막 명령은 Ctrl+C로 종료한다. `/end_pose` 타입은 `geometry_msgs/msg/Pose`여야 한다.
수동으로 자세를 바꾸고 `/end_pose`를 다시 읽었을 때 위치·방향이 실제 변화에 맞게 바뀌어야 한다.
`end_pose_stamped`의 시각도 새 피드백에 따라 갱신되어야 한다.
노드가 일정 주기로 메시지를 발행한다는 사실만으로 실제 피드백 수신이 확인되지는 않는다.

**확인 기준:** 실제 팔 자세를 따라 값이 바뀌고 시각이 갱신된다.
앞선 점검에서는 주기 CAN 피드백이 없었으므로 이 단계는 반드시 다시 확인한다.
값이 0으로 고정되거나 갱신되지 않으면 전원·본체 CAN 연결·teaching/역할 상태를 먼저 확인한다.
`auto_enable:=false` 자체는 teaching 전환 명령이 아니다.

## 6. 마커 인식 확인 — 터미널 C

실측 길이가 80mm이면 다음을 실행한다.

```bash
ros2 run aruco_ros single --ros-args \
  -p marker_id:=582 -p marker_size:=0.08 \
  -p camera_frame:=camera_color_optical_frame \
  -p reference_frame:=camera_color_optical_frame \
  -p marker_frame:=handeye_marker -p image_is_rectified:=false \
  -r /image:=/camera/camera/color/image_raw \
  -r /camera_info:=/camera/camera/color/camera_info
```

터미널 E에서 `/aruco_single/result` 영상을 선택하고 다음도 확인한다.

```bash
ros2 topic echo /aruco_single/pose --once
```

**확인 기준:** 영상에 ID 582의 테두리·좌표축이 표시된다.
pose의 `header.frame_id`가 위 color optical frame과 일치하고, `position.z`가 양수이며
실제 카메라와 마커 사이 거리와 비슷한 크기(m)다.
검출이 안 되면 dictionary·ID·크기·초점·조명·영상 토픽부터 확인한다.

브라우저로 확인하려면 별도 ROS 터미널에서 제공된 구독 전용 미리보기를 실행한다.
이미 `http://localhost:8765`가 열려 있다면 새로 실행하지 않고 그 화면을 새로고침한다.

```bash
source ~/capstone_release/calibration_ros_ws/activate.sh
python ~/capstone_release/calibration_ros_ws/tools/preview_ros.py --port 8765
```

이 미리보기는 ROS의 ArUco 결과 영상과 두 pose를 구독하며 카메라 장치를 직접 열지 않는다.
VS Code 원격 접속이면 8765 포트를 전달한다.
`마커 ID 582 검출됨`, `PiPER 끝단 pose 수신 중`이 모두 표시되어야 한다.
그리퍼에 가리거나 영상 밖으로 잘린 마커는 수집에 사용할 수 없다.
아직 샘플이 없으면 마커 위치를 다시 정해도 된다. 수집 시작 후에는 마커를 고정한다.

## 7. 정지 자세 수집 — 터미널 D

4·5·6단계가 모두 통과한 뒤 실행한다.

```bash
ros2 run handeye_calibration_ros handeye_calibration --ros-args \
  -p mode:=eye_in_hand -p min_num:=15 \
  -p piper_topic:=/end_pose -p marker_topic:=/aruco_single/pose \
  -p result_save_path:=~/capstone_release/rgbd_capture/calibration/ros_results
```

한 자세에서 다음 순서를 반복한다.

1. 카메라에 마커 전체가 보이도록 팔 자세를 수동으로 바꾼다.
2. 팔을 멈추고 흔들림이 가라앉을 때까지 1~2초 기다린다.
3. `/aruco_single/result` 영상에 ID·축이 보이는지 확인한다.
4. 터미널 D에서 Enter를 한 번 누른다.
5. `wait marker data... [ok]`, `wait piper data... [ok]`와 두 pose 출력이 끝날 때까지 멈춰 있는다.
6. 다음 자세로 바꾼다. 같은 자세에서 Enter를 여러 번 누르지 않는다.

15~20개 정도를 수집한다. 정면 근처·좌우 기울기·앞뒤 기울기·대각선 기울기를 섞고
거리와 좌우 위치도 조금씩 바꾼다. 한 축 회전이나 평행 이동만 반복하지 않는다.
항상 마커 전체와 흰 여백이 보여야 한다.

| 키 | 동작 |
| --- | --- |
| Enter | 한 쌍 수집 |
| d 후 Enter | 마지막 관측 삭제 |
| q 후 Enter | 최소 수집 수를 채운 뒤 계산·저장 |
| c 후 Enter | 계산 없이 종료 |

upstream은 마커와 팔 메시지를 순서대로 읽는다. 두 메시지를 받는 동안 팔이 움직이면
서로 다른 자세를 짝지을 수 있다. 마커 위치·카메라 장착이 바뀌면 수집을 처음부터 다시 한다.

## 8. 계산 결과 확인·가져오기

수집 후 터미널 D에서 `q` 후 Enter를 누른다.
터미널에 저장된 `*_calibration.json`의 실제 경로가 출력된다.
파일에는 `position`과 `orientation`(xyzw quaternion)이 들어 있다.

새 Python 터미널을 열고 다음을 실행한다. `RESULT_JSON`에는 방금 출력된 파일 경로를 넣는다.

```bash
source ~/capstone_release/rgbd_capture/activate.sh
cd ~/capstone_release/rgbd_capture
read -r -p 'ROS 결과 JSON 절대경로: ' RESULT_JSON
fixed-grasp handeye-import "$RESULT_JSON" \
  --mode eye_in_hand --camera-serial REPLACE_WITH_DEVICE_SERIAL
```

`calibration/handeye.json`에 `T_E_C`를 저장한다. 가져오기 직후 `verified=false`는 정상이다.
ROS end_pose의 끝단과 로컬 FK 끝단 E가 같아야 하며, 다르면 프레임 변환이 필요하다.
이 조건과 `--frame-transforms` 형식은 [상세 문서](HANDEYE.ko.md)의 프레임 절을 따른다.

## 9. 전체 장면으로 보정 확인

ROS 카메라·PiPER·ArUco·브라우저 미리보기를 Ctrl+C로 종료한다.
위 Python 환경에서 다음을 실행한다.

```bash
fixed-grasp view --inspect-handeye --hz 3 --port 8765
```

[http://localhost:8765](http://localhost:8765)을 열거나 새로고침한다.
실제 RGB-D, 실제 관절 피드백으로 표시한 로봇, 가져온 보정으로 변환한 점군을 함께 본다.

1. 마커를 고정하고 팔을 잠시 멈춘다.
2. **현재 마커를 기준으로 고정**을 누른다. 청록색 점선이 비교 기준이다.
3. 마커가 보이도록 팔을 수동으로 움직여 다른 자세를 만든다.
4. 1~2초 멈춘 뒤 노란 현재 마커가 점선에서 얼마나 벗어나는지 확인한다.
5. **마커 확대**와 **전체 보기**로 전환하며 앞뒤·좌우로 기울인 여러 자세를 확인한다.

마커가 고정되어 있는데 팔 자세에 따라 베이스 좌표의 마커가 움직여 보이면
보정값·장착 고정·마커 검출·로봇 좌표 등을 점검해야 한다.
처음 기준과 0mm로 겹친다는 사실만으로 보정 정확도가 확인되는 것은 아니다.
이 화면에서 자세를 저장할 필요는 없으며 `verified`도 변경되지 않는다.

## 10. 독립 검증 후 파지에 적용

실제 파지용으로 사용하기 전에는 계산에 사용하지 않은 별도 자세에서 확인한다.
현재 제공되는 검증 수집기는 체커보드 기반이다.
위 전체 시각화와 ROS 카메라·PiPER 노드를 종료한 뒤,
고정한 검증용 체커보드를 서로 다른 자세에서 수집한다.
예시 규격은 기존 9×6 내부 코너·25mm 체커보드다.

```bash
fixed-grasp handeye-sample --columns 9 --rows 6 --square-m 0.025 \
  --samples calibration/validation_samples.json
```

최소 12개를 수집한 뒤 같은 결과를 검증 관측과 함께 가져온다.

```bash
fixed-grasp handeye-import "$RESULT_JSON" \
  --mode eye_in_hand --camera-serial REPLACE_WITH_DEVICE_SERIAL \
  --validation-samples calibration/validation_samples.json
```

프레임 변환을 썼다면 여기에도 같은 `--frame-transforms`를 넣는다.
기본 기준은 고정 보드의 위치 RMS 5mm·회전 RMS 1°다.
이 검사는 가져온 행렬을 재계산하지 않는다.
`verified=true`와 작업 영역 기준점 실측을 확인하고 TCP를 별도로 보정한다.

참고: [AgileX 보정 패키지](https://github.com/agilexrobotics/handeye_calibration_ros),
[PiPER ROS](https://github.com/agilexrobotics/piper_ros/tree/humble),
[RealSense ROS](https://github.com/realsenseai/realsense-ros),
[aruco_ros](https://github.com/pal-robotics/aruco_ros/tree/humble-devel).
