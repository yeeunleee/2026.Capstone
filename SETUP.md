# 설치와 실행

Ubuntu 24.04, ROS 2 Jazzy, Python 3.12를 기준으로 합니다. 파지 계획에는 Jetson Thor의 CUDA 환경을 사용했습니다. 아래 명령은 저장소 루트에서 실행합니다.

## 1. 외부 소스 가져오기

ROS 2 Jazzy, colcon, vcstool, SocketCAN 도구를 설치한 뒤 외부 소스를 가져오고 Scout 드라이버와 GraspGenX에 패치를 적용합니다.

```bash
vcs import . < upstream.repos
git -C robot_stack/scout/ros2_ws/src/scout_ros2 apply "$PWD/patches/scout_ros2.patch"
git -C grasp_pipeline/vendor/GraspGenX apply "$PWD/patches/GraspGenX.patch"
```

소스와 모델의 출처는 [외부 의존성과 라이선스](THIRD_PARTY.md)에서 확인할 수 있습니다.

## 2. Python과 ROS 2 환경 준비

Scout 관제, MCP 스킬, PiPER 장비 제어에 각각 Python 환경을 만듭니다. 관제에는 OpenCV, NumPy, SciPy, PyYAML과 ROS Python 패키지가 필요합니다.

```bash
python3 -m venv --system-site-packages robot_stack/scout/.venv
python3 -m venv --system-site-packages robot_stack/brain/.venv
robot_stack/brain/.venv/bin/python -m pip install -r robot_stack/brain/requirements.txt
python3 -m venv piper_realsense/.venv
piper_realsense/.venv/bin/python -m pip install -e piper_realsense/vendor/pyAgxArm -e piper_realsense
```

CUDA 환경과 파지 모델은 [파지 설치 안내](grasp_pipeline/README.ko.md)를 따라 준비합니다.

ROS 2 환경을 불러온 뒤 작업공간을 빌드합니다.

```bash
source /opt/ros/jazzy/setup.bash
bash robot_stack/scout/scripts/build.bash
bash robot_stack/detection_skill/build.bash
bash robot_stack/grasp_skill/build.bash
(cd robot_stack/arm_action_ws && colcon build --symlink-install)
```

Nav2 플러그인 소스는 [debug_ws/src](robot_stack/nav2_baseline/debug_ws/src/)에 있습니다. 주행 런처는 `navigation_rpp_debug`를 빌드한 `install-v2`와 `navigation_input_wait_bt`를 빌드한 `install-input-wait`를 불러옵니다.

```bash
cd robot_stack/nav2_baseline/debug_ws
colcon build --packages-select navigation_rpp_debug --build-base build-v2 --install-base install-v2
colcon build --packages-select navigation_input_wait_bt --build-base build-input-wait --install-base install-input-wait
```

기존 ROS 2 파지 경로도 사용하는 경우, 파지 환경과 모델을 설치한 뒤 저장소 루트에서 `python3 tools/link_grasp_runtime.py`를 실행합니다.

## 3. 장비와 지도 설정

1. [환경변수 예제](robot_stack/control_center/.env.example)를 같은 폴더의 `.env`로 복사해 D435 시리얼, Scout 어댑터 시리얼, PiPER CAN 인터페이스를 입력합니다. [PiPER 설정 예제](piper_realsense/config/mobile.example.toml)는 `mobile.toml`로 복사한 뒤 연결된 장비에 맞게 수정합니다.
2. PiPER 관측 자세와 좌우 바구니 투하 자세를 저장합니다. [카메라와 팔 사이의 좌표 보정](rgbd_capture/calibration/HANDEYE.ko.md)은 장비에 맞춰 진행합니다. 보정 폴더의 `.example.json`은 파일 형식 예제입니다.
3. `robot_stack/slam_stack/maps/`에 지도를 등록합니다. 같은 지도에 배달 목적지를 등록하려면 [목적지 설정 예제](robot_stack/brain/places.example.json)와 [장소 등록 안내](robot_stack/brain/README.md)를 참고하세요. 재위치추정 모델은 [모델 준비 스크립트](robot_stack/relocalization_benchmark/scripts/bootstrap.py)로 준비합니다.

## 4. 웹 실행

`robot_stack/`에서 아래 세 명령을 위에서부터 각각 다른 터미널에서 실행합니다. MCP 스킬을 처음 실행하면 사용자 웹이 읽는 로컬 토큰이 생성됩니다. 관제 터미널에서는 실행 전에 장비 설정을 불러옵니다.

```bash
set -a
source control_center/.env
set +a
```

| 순서 | 명령 | 주소 |
| --- | --- | --- |
| 관제 | `bash control_center/run.bash` | `http://127.0.0.1:8080/operator/` |
| MCP 스킬 | `bash brain/run.bash --host 127.0.0.1` | `http://127.0.0.1:8765/mcp` |
| 사용자 웹 | `brain/.venv/bin/python -B brain/user_web.py --host 127.0.0.1` | `http://127.0.0.1:8770/` |

음성 인식은 [STT 서비스 예제](robot_stack/brain/systemd/scout-user-stt.service.example)를 참고하세요. systemd 서비스의 작업 디렉터리는 클론한 위치에 맞춰 설정합니다.

## 오프라인 검사

관제 단위 테스트는 [control_center/tests](robot_stack/control_center/tests/)에 있습니다. ROS 2 오프라인 검사는 [run_offline_checks.sh](robot_stack/diagnostics/run_offline_checks.sh)를 사용합니다. 저장 지도나 장비 설정이 필요한 검사는 해당 파일을 먼저 준비하세요.
